"""Pluggable embedding backends, vector math, chunking, and content/credential guards.

Supports:
- FastEmbedder: local ONNX embeddings via fastembed (default BAAI/bge-small-en-v1.5, 384-dim).
- HashEmbedder: deterministic pure-stdlib feature-hashing embedder for zero-download tests & CI.
- Transparent NumPy acceleration with automatic pure-Python array('f') fallback.
- Shared contentless (<5 alphanumeric) and configurable credential guards used at both
  index-time and serve-time so indexing and retrieval never drift apart.
"""

from __future__ import annotations

import array
import hashlib
import importlib.util
import math
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from typing import Iterable, Protocol, Sequence, runtime_checkable

try:
    import numpy as _np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    _np = None
    HAS_NUMPY = False

EMBED_MODEL_DEFAULT = "BAAI/bge-small-en-v1.5"
EMBED_DIM_DEFAULT = 384

# ---------- Contentless & credential guards ----------

# A row with fewer than 5 letters or digits produces a degenerate near-empty
# vector that sits close to unrelated queries. One predicate governs both index
# time and serve time.
MIN_CONTENT_ALNUM = 5

DEFAULT_CREDENTIAL_TAGS: tuple[str, ...] = (
    "secret",
    "api-key",
    "credential",
    "passphrase",
    "key-handling",
    "bot-token",
    "api-token",
    "access-token",
    "-token-class",
)

DEFAULT_CREDENTIAL_PATTERNS: tuple[str, ...] = (
    "sk-ant-",
    "sk-proj-",
    "ghp_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "AKIA",
    "-----BEGIN",
    "AIza",
)

DEFAULT_CREDENTIAL_REGEXES: tuple[re.Pattern, ...] = (
    re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_-]{30,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
)


def has_content(text: str | None) -> bool:
    """True when `text` contains at least MIN_CONTENT_ALNUM Unicode alphanumerics."""
    n = 0
    for ch in text or "":
        if ch.isalnum():
            n += 1
            if n >= MIN_CONTENT_ALNUM:
                return True
    return False


@dataclass
class CredentialGuard:
    """Configurable credential detector for associative search suppression.

    Deliberately avoids bare substring tags like 'token' so prose about tokenizers
    or token budgets is never suppressed. Credentials remain stored in SQLite and
    accessible via explicit ID or tag queries (`memory_query`), but are excluded
    from unprompted associative surfaces (`memory_surprise_search`, `recall`).
    """

    tags: tuple[str, ...] = DEFAULT_CREDENTIAL_TAGS
    patterns: tuple[str, ...] = DEFAULT_CREDENTIAL_PATTERNS
    regexes: tuple[re.Pattern, ...] = DEFAULT_CREDENTIAL_REGEXES
    extra_tags: tuple[str, ...] = field(default_factory=tuple)
    extra_patterns: tuple[str, ...] = field(default_factory=tuple)
    enabled: bool = True

    def is_credential(self, tags: str | None, content: str | None = "") -> bool:
        if not self.enabled:
            return False
        t = (tags or "").lower()
        all_tags = self.tags + self.extra_tags
        if t and any(marker in t for marker in all_tags):
            return True
        c = content or ""
        if not c:
            return False
        all_patterns = self.patterns + self.extra_patterns
        if any(pat in c for pat in all_patterns):
            return True
        return any(rx.search(c) for rx in self.regexes)


_GUARD = CredentialGuard()


def get_credential_guard() -> CredentialGuard:
    return _GUARD


def set_credential_guard(guard: CredentialGuard) -> None:
    global _GUARD
    _GUARD = guard


def is_credential_row(tags: str | None, content: str | None = "") -> bool:
    """Check whether a row matches the active credential guard."""
    return _GUARD.is_credential(tags, content)


def is_indexable(
    title: str | None,
    tags: str | None,
    content: str | None = None,
    guard: CredentialGuard | None = None,
) -> bool:
    """True when a row is eligible for semantic embedding and associative search.

    Declines credentials and contentless (<5 alnum) rows at index time so secrets
    and degenerate stubs are structurally absent from vector search while remaining
    reachable by direct ID or tag lookup.
    """
    g = guard or _GUARD
    if g.is_credential(tags, content or ""):
        return False
    if content is not None and not has_content(f"{title or ''} {content}"):
        return False
    return True


# ---------- Float32 BLOB encoding & pure-Python / NumPy vector math ----------


def normalize_vec(values: Sequence[float]):
    """Return an L2-normalized float32 vector (NumPy ndarray if installed, else list[float])."""
    if HAS_NUMPY:
        arr = _np.asarray(values, dtype=_np.float32)
        norm = float(_np.linalg.norm(arr))
        if norm > 0.0 and math.isfinite(norm):
            arr = arr / norm
        return arr
    vals = [float(x) for x in values]
    norm = math.sqrt(sum(x * x for x in vals))
    if norm > 0.0 and math.isfinite(norm):
        inv = 1.0 / norm
        vals = [x * inv for x in vals]
    return vals


def encode_blob(vec) -> bytes:
    """Encode a float vector as IEEE-754 little-endian float32 bytes."""
    if HAS_NUMPY:
        return _np.asarray(vec, dtype="<f4").tobytes()
    a = array.array("f", vec)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def decode_blob(blob: bytes):
    """Decode IEEE-754 little-endian float32 bytes into a vector."""
    if HAS_NUMPY:
        return _np.frombuffer(blob, dtype="<f4").astype(_np.float32, copy=False)
    a = array.array("f")
    a.frombytes(blob)
    if sys.byteorder != "little":
        a.byteswap()
    return a


def vec_dim(vec) -> int:
    return int(vec.shape[0]) if HAS_NUMPY and hasattr(vec, "shape") else len(vec)


def vec_norm(vec) -> float:
    if HAS_NUMPY:
        return float(_np.linalg.norm(vec))
    return math.sqrt(sum(x * x for x in vec))


def dot_vec(a, b) -> float:
    """Dot product of two equal-length float32 vectors."""
    if HAS_NUMPY:
        return float(_np.dot(a, b))
    return float(sum(x * y for x, y in zip(a, b)))


def batch_dots(vecs: list, query_vec) -> list[float]:
    """Compute dot products between a list of vectors and one query vector."""
    if not vecs:
        return []
    if HAS_NUMPY:
        mat = _np.vstack(vecs)
        q = _np.asarray(query_vec, dtype=_np.float32)
        return [float(x) for x in (mat @ q)]
    q_list = list(query_vec)
    return [float(sum(x * y for x, y in zip(v, q_list))) for v in vecs]


# ---------- Pluggable Embedder Protocol ----------


@runtime_checkable
class Embedder(Protocol):
    """Protocol for pluggable text embedding backends."""

    model_id: str
    dim: int
    proc_min_sim: float
    proc_near_sim: float

    def embed_one(self, text: str):
        """Return an L2-normalized float32 vector of length `self.dim`."""
        ...

    def embed_batch(self, texts: list[str]) -> list:
        """Return a list of L2-normalized float32 vectors."""
        ...


_WORD_RE = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic, pure-stdlib feature-hashing embedder.

    Projects word unigrams, word bigrams, and character 4-grams into a fixed-dim
    L2-normalized float32 space via signed BLAKE2b hashing. Designed for zero-download
    offline tests, CI, and smoke runs where deterministic lexical/subword similarity
    is needed without downloading ONNX weights.
    """

    def __init__(
        self,
        dim: int = EMBED_DIM_DEFAULT,
        model_id: str | None = None,
        proc_min_sim: float = 0.28,
        proc_near_sim: float = 0.14,
    ):
        self.dim = int(dim)
        self.model_id = model_id or f"hash-ngram-{self.dim}"
        self.proc_min_sim = float(proc_min_sim)
        self.proc_near_sim = float(proc_near_sim)

    def _project(self, feature: str, weight: float, buckets: list[float]) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % self.dim
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        buckets[idx] += sign * weight

    def embed_one(self, text: str):
        buckets = [0.0] * self.dim
        norm_text = (text or "").lower()
        words = _WORD_RE.findall(norm_text)
        for w in words:
            self._project(f"w:{w}", 2.0, buckets)
            if len(w) >= 4:
                padded = f"<{w}>"
                for i in range(len(padded) - 3):
                    self._project(f"c:{padded[i:i + 4]}", 0.6, buckets)
        for i in range(len(words) - 1):
            self._project(f"b:{words[i]}_{words[i + 1]}", 1.5, buckets)
        return normalize_vec(buckets)

    def embed_batch(self, texts: list[str]) -> list:
        return [self.embed_one(t) for t in texts]


class FastEmbedder:
    """Local ONNX embedder backed by fastembed (default BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_id: str = EMBED_MODEL_DEFAULT,
        dim: int = EMBED_DIM_DEFAULT,
        proc_min_sim: float = 0.62,
        proc_near_sim: float = 0.45,
    ):
        self.model_id = model_id
        self.dim = int(dim)
        self.proc_min_sim = float(proc_min_sim)
        self.proc_near_sim = float(proc_near_sim)
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "FastEmbedder requires the optional 'fastembed' package. "
                    "Install with `pip install smart-memory[embeddings]` or set "
                    "SMART_MEMORY_EMBEDDER=hash for deterministic offline mode."
                ) from exc
            self._model = TextEmbedding(self.model_id)
        return self._model

    def embed_one(self, text: str):
        model = self._load()
        raw = next(iter(model.embed([text])))
        return normalize_vec(raw)

    def embed_batch(self, texts: list[str]) -> list:
        if not texts:
            return []
        model = self._load()
        return [normalize_vec(vec) for vec in model.embed(texts)]


_ACTIVE_EMBEDDER: Embedder | None = None


def set_embedder(embedder: Embedder) -> None:
    """Explicitly set the active embedder instance."""
    global _ACTIVE_EMBEDDER
    _ACTIVE_EMBEDDER = embedder


def reset_embedder() -> None:
    """Clear the cached embedder so the next call re-reads environment config."""
    global _ACTIVE_EMBEDDER
    _ACTIVE_EMBEDDER = None


def get_embedder(backend: str | None = None) -> Embedder:
    """Return the active Embedder configured via argument or SMART_MEMORY_EMBEDDER.

    Values:
      - 'fastembed': FastEmbedder (requires optional fastembed install)
      - 'hash': HashEmbedder (deterministic pure-stdlib offline embedder)
      - 'auto' (default): FastEmbedder if fastembed is installed, else raises a
        clear RuntimeError explaining both options.
    """
    global _ACTIVE_EMBEDDER
    if backend is None and _ACTIVE_EMBEDDER is not None:
        return _ACTIVE_EMBEDDER

    mode = (backend or os.environ.get("SMART_MEMORY_EMBEDDER", "auto")).strip().lower()
    if mode == "hash":
        emb: Embedder = HashEmbedder()
    elif mode == "fastembed":
        if importlib.util.find_spec("fastembed") is None:
            raise RuntimeError(
                "SMART_MEMORY_EMBEDDER=fastembed requested, but 'fastembed' is not installed. "
                "Install with `pip install smart-memory[embeddings]` or set SMART_MEMORY_EMBEDDER=hash."
            )
        emb = FastEmbedder()
    elif mode == "auto":
        if importlib.util.find_spec("fastembed") is not None:
            emb = FastEmbedder()
        else:
            raise RuntimeError(
                "No embedding backend available: 'fastembed' is not installed. "
                "Install with `pip install smart-memory[embeddings]` for neural embeddings, "
                "or set SMART_MEMORY_EMBEDDER=hash for deterministic zero-download mode."
            )
    else:
        raise ValueError(
            f"Unknown SMART_MEMORY_EMBEDDER={mode!r}; expected 'auto', 'fastembed', or 'hash'."
        )

    if backend is None:
        _ACTIVE_EMBEDDER = emb
    return emb


# ---------- Chunking & persistence ----------

CHUNK_MIN_CHARS = 2000
CHUNK_CHARS = 1500
CHUNK_STEP = 1200
CHUNK_TITLE_CHARS = 200


def chunk_source_hash(title: str | None, content: str | None) -> str:
    return hashlib.sha256(
        f"{title or ''}\n\n{content or ''}".encode("utf-8", "replace")
    ).hexdigest()[:16]


def chunk_texts(title: str | None, content: str | None) -> list[str]:
    """Split long memories into overlapping title-prefixed windows.

    Returns [] when title + content fits within CHUNK_MIN_CHARS (a single
    whole-row vector already sees the entire text).
    """
    t = (title or "")[:CHUNK_TITLE_CHARS]
    body = content or ""
    if len(f"{t}\n\n{body}") <= CHUNK_MIN_CHARS:
        return []
    out: list[str] = []
    for k in range(0, len(body), CHUNK_STEP):
        piece = body[k : k + CHUNK_CHARS]
        if has_content(piece):
            out.append(f"{t}\n\n{piece}")
        if k + CHUNK_CHARS >= len(body):
            break
    return out


def store_chunks(
    conn: sqlite3.Connection,
    entry_id: int,
    title: str | None,
    content: str | None,
    embedder: Embedder | None = None,
) -> int:
    """Embed and store overlapping chunk vectors for a long memory.

    Embeds before opening the write transaction so SQLite write locks stay brief.
    """
    emb = embedder or get_embedder()
    texts = chunk_texts(title, content)
    h = chunk_source_hash(title, content)
    vecs = emb.embed_batch(texts) if texts else []
    conn.execute("DELETE FROM memory_chunk_embeddings WHERE entry_id = ?", (entry_id,))
    if texts:
        conn.executemany(
            "INSERT INTO memory_chunk_embeddings "
            "(entry_id, chunk_no, embedding, model_id, src_hash) VALUES (?, ?, ?, ?, ?)",
            [(entry_id, i, encode_blob(v), emb.model_id, h) for i, v in enumerate(vecs)],
        )
    conn.commit()
    return len(texts)


def embed_and_store(
    conn: sqlite3.Connection,
    entry_id: int,
    title: str,
    content: str,
    tags: str | None,
    embedder: Embedder | None = None,
    strict: bool = False,
) -> bool | tuple[bool, str | None]:
    """Embed an indexable memory and store its whole-row and chunk vectors.

    When strict=True returns:
      (True, None)              — embedded and stored
      (False, None)             — declined by design (credential or <5 alnum)
      (False, "<Class>: msg")   — backend error with cause
    """
    if not is_indexable(title, tags, content):
        return (False, None) if strict else False
    try:
        emb = embedder or get_embedder()
        vec = emb.embed_one(f"{title}\n\n{content}")
        conn.execute(
            "INSERT OR REPLACE INTO memory_embeddings (entry_id, embedding, model_id) "
            "VALUES (?, ?, ?)",
            (entry_id, encode_blob(vec), emb.model_id),
        )
        conn.commit()
        try:
            store_chunks(conn, entry_id, title, content, embedder=emb)
        except Exception:
            pass
        return (True, None) if strict else True
    except Exception as exc:
        if strict:
            return False, f"{exc.__class__.__name__}: {exc}"
        return False


def delete_embedding(conn: sqlite3.Connection, entry_id: int) -> None:
    conn.execute("DELETE FROM memory_embeddings WHERE entry_id = ?", (entry_id,))
    conn.execute("DELETE FROM memory_chunk_embeddings WHERE entry_id = ?", (entry_id,))
    conn.commit()


def chunk_max_sims(
    conn: sqlite3.Connection,
    query_vec,
    entry_ids: Iterable[int] | None = None,
    model_id: str | None = None,
) -> dict[int, float]:
    """Return {entry_id: best chunk cosine similarity} for candidate memories."""
    params: list = []
    where_parts: list[str] = []
    if model_id:
        where_parts.append("model_id = ?")
        params.append(model_id)

    rows: list = []
    if entry_ids is None:
        sql = "SELECT entry_id, embedding FROM memory_chunk_embeddings"
        if where_parts:
            sql += " WHERE " + " AND ".join(where_parts)
        rows = conn.execute(sql, params).fetchall()
    else:
        ids_list = list(dict.fromkeys(int(i) for i in entry_ids if i is not None))
        if not ids_list:
            return {}
        for start in range(0, len(ids_list), 900):
            part = ids_list[start : start + 900]
            conds = list(where_parts) + [f"entry_id IN ({','.join('?' * len(part))})"]
            rows.extend(
                conn.execute(
                    f"SELECT entry_id, embedding FROM memory_chunk_embeddings WHERE {' AND '.join(conds)}",
                    params + part,
                ).fetchall()
            )

    if not rows:
        return {}

    expected_bytes = vec_dim(query_vec) * 4
    valid_ids: list[int] = []
    valid_vecs: list = []
    for eid, blob in rows:
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            continue
        if len(blob) != expected_bytes:
            continue
        valid_ids.append(eid)
        valid_vecs.append(decode_blob(blob))

    if not valid_vecs:
        return {}

    sims = batch_dots(valid_vecs, query_vec)
    best: dict[int, float] = {}
    for eid, s in zip(valid_ids, sims):
        if s > best.get(eid, -2.0):
            best[eid] = s
    return best


def sweep_unembedded(
    conn: sqlite3.Connection,
    embedder: Embedder | None = None,
    limit: int | None = None,
) -> dict:
    """Re-embed indexable memories that lack a stored vector."""
    sql = (
        "SELECT m.id, m.title, m.content, m.tags FROM memories m "
        "LEFT JOIN memory_embeddings e ON e.entry_id = m.id "
        "WHERE e.entry_id IS NULL AND m.retired_at IS NULL"
    )
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    rows = conn.execute(sql).fetchall()
    repaired, still_failing, declined = [], [], 0
    for mid, title, content, tags in rows:
        if not is_indexable(title, tags, content):
            declined += 1
            continue
        ok, _cause = embed_and_store(
            conn, mid, title, content, tags, embedder=embedder, strict=True
        )
        if ok:
            repaired.append(mid)
        else:
            still_failing.append(mid)
    return {
        "examined": len(rows),
        "repaired": repaired,
        "still_failing": still_failing,
        "declined_by_design": declined,
    }
