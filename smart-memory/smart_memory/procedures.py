"""Procedural memory bag: 3-field freshness, retired constraints, and loud misses.

Stored in a separate table from episodic memories because an episode ages gently
while a procedure becomes more hazardous as dependencies drift.
"""

from __future__ import annotations

import datetime as dt
import os
import socket
import sqlite3
import time

from smart_memory import db, embedder as emb_mod

VALID_TYPES = ("procedure", "constraint", "retired_constraint")
STALE_DAYS = int(os.environ.get("SMART_MEMORY_PROC_STALE_DAYS", "45"))

PROC_SHAPE = ("USE WHEN", "PRECONDITIONS", "STEPS", "FAILURE MODES", "VERIFY")

_COLS = (
    "id",
    "created_at",
    "updated_at",
    "author",
    "namespace",
    "type",
    "title",
    "content",
    "depends_on",
    "verified_on",
    "deps_checked_on",
    "last_known_negative",
    "retired_reason",
    "verified_host",
    "deps_checked_host",
)


def _short_host(host: str | None) -> str:
    h = (host or socket.gethostname()).strip()
    return h.split(".", 1)[0].lower() if h else "unknown"


def _shape_warning(content: str) -> str | None:
    up = (content or "").upper()
    missing = [h for h in PROC_SHAPE if h not in up]
    if not missing:
        return None
    return (
        "Procedure content is missing recommended sections: "
        + ", ".join(missing)
        + ". Recommended shape: USE WHEN / PRECONDITIONS / STEPS / FAILURE MODES / VERIFY."
    )


def _normalize_deps(depends_on: str | None) -> str | None:
    if not (depends_on or "").strip():
        return None
    toks = [t.strip() for t in depends_on.split(",") if t.strip()]
    return ",".join(toks) if toks else None


def _embed_proc(
    conn: sqlite3.Connection,
    proc_id: int,
    title: str,
    content: str,
    embedder: emb_mod.Embedder | None = None,
) -> bool:
    try:
        emb = embedder or emb_mod.get_embedder()
        vec = emb.embed_one(f"{title}\n\n{content}")
        conn.execute(
            "INSERT OR REPLACE INTO proc_embeddings (proc_id, embedding, model_id) "
            "VALUES (?, ?, ?)",
            (proc_id, emb_mod.encode_blob(vec), emb.model_id),
        )
        conn.commit()
        return True
    except Exception:
        return False


def _row_dict(row) -> dict:
    return {col: row[i] for i, col in enumerate(_COLS)}


def _attach_per_host_failures(conn: sqlite3.Connection, entries: list[dict]) -> None:
    if not entries:
        return
    ids = [e["id"] for e in entries if e.get("id") is not None]
    if not ids:
        return
    try:
        rows = conn.execute(
            "SELECT proc_id, host, COUNT(*) FROM proc_dep_checks "
            f"WHERE status = 'failed' AND proc_id IN ({','.join('?' * len(ids))}) "
            "GROUP BY proc_id, host",
            ids,
        ).fetchall()
    except sqlite3.OperationalError:
        return
    by_id: dict[int, list[tuple[str, int]]] = {}
    for pid, host, cnt in rows:
        by_id.setdefault(pid, []).append((host, cnt))
    for e in entries:
        if e["id"] in by_id:
            e["per_host_failures"] = sorted(by_id[e["id"]])


def freshness_note(entry: dict, stale_days: int = STALE_DAYS) -> str:
    """Compute a human- and agent-readable freshness string at read time."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

    def _days(ts: str | None) -> int | None:
        if not ts:
            return None
        try:
            parsed = dt.datetime.fromisoformat(ts.replace("Z", ""))
            return max(0, (now - parsed).days)
        except ValueError:
            return None

    ptype = entry["type"]
    v = _days(entry.get("verified_on"))
    neg = _days(entry.get("last_known_negative"))
    on = f" on {entry['verified_host']}" if entry.get("verified_host") else ""
    dep = f" | depends on: {entry['depends_on']}" if entry.get("depends_on") else ""
    dc = _days(entry.get("deps_checked_on"))
    if dc is not None:
        dep += f" | deps checked {dc}d ago on {entry.get('deps_checked_host') or 'unrecorded host'}"
    ph = entry.get("per_host_failures")
    if ph:
        dep += " | FAILS on " + ", ".join(
            f"{host} ({n} dep{'s' if n != 1 else ''})" for host, n in ph
        )

    if ptype == "constraint":
        if neg is None:
            return f"constraint NEVER touched — verify the wall before relying on it{dep}"
        flag = " — STALE, re-test whether the constraint still holds" if neg > stale_days else ""
        return f"wall last touched {neg}d ago{on}{flag}{dep}"
    if ptype == "retired_constraint":
        base = "RETIRED constraint (barrier no longer applies)"
        reason = f" [{entry['retired_reason']}]" if entry.get("retired_reason") else ""
        if v is None:
            return f"{base}{reason}; retirement never re-verified{dep}"
        return f"{base}{reason}; last re-verified {v}d ago{on}{dep}"
    if v is None:
        return f"NEVER verified (recorded, not proven){dep}"
    flag = " — STALE, re-verify before trusting" if v > stale_days else ""
    return f"verified {v}d ago{on}{flag}{dep}"


def proc_save(
    conn: sqlite3.Connection,
    author: str,
    title: str,
    content: str,
    type: str = "procedure",
    namespace: str | None = None,
    depends_on: str | None = None,
    retired_reason: str | None = None,
    verified_now: bool = True,
    host: str | None = None,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Save a procedure, constraint, or retired_constraint with 3-field freshness."""
    ptype = db.norm_id(type) or "procedure"
    if ptype not in VALID_TYPES:
        return {
            "ok": False,
            "error": "bad_type",
            "message": f"type must be one of {VALID_TYPES} (got {type!r})",
        }
    if not (author or "").strip():
        return {"ok": False, "error": "missing_author", "message": "author is required."}
    if not (title or "").strip() or not (content or "").strip():
        return {
            "ok": False,
            "error": "missing_fields",
            "message": "Both title and content are required.",
        }

    norm_author = db.canonical_authors(author)
    norm_ns = db.norm_id(namespace) or None
    deps = _normalize_deps(depends_on)
    stamp_col = "last_known_negative" if ptype == "constraint" else "verified_on"
    v_host = _short_host(host) if verified_now else None

    cur = conn.execute(
        f"INSERT INTO procedures (author, namespace, type, title, content, depends_on, "
        f"retired_reason, {stamp_col}, verified_host) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, CASE WHEN ? THEN datetime('now') ELSE NULL END, ?)",
        (
            norm_author,
            norm_ns,
            ptype,
            title.strip(),
            content.strip(),
            deps,
            (retired_reason.strip() if isinstance(retired_reason, str) and retired_reason.strip() else None),
            int(bool(verified_now)),
            v_host,
        ),
    )
    pid = int(cur.lastrowid)
    conn.commit()
    embedded = _embed_proc(conn, pid, title.strip(), content.strip(), embedder=embedder)
    out: dict = {"ok": True, "id": pid, "type": ptype, "embedded": embedded}
    if ptype == "procedure":
        warn = _shape_warning(content)
        if warn:
            out["shape_warning"] = warn
    return out


def proc_update(
    conn: sqlite3.Connection,
    proc_id: int,
    content: str | None = None,
    depends_on: str | None = None,
    type: str | None = None,
    retired_reason: str | None = None,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Update a procedure's content, dependencies, or type WITHOUT touching verified_on."""
    if content is None and depends_on is None and type is None and retired_reason is None:
        return {"ok": False, "error": "nothing_to_update", "message": "Nothing to update."}
    sets = ["updated_at = datetime('now')"]
    params: list = []
    if content is not None:
        sets.append("content = ?")
        params.append(content.strip())
    if depends_on is not None:
        sets.append("depends_on = ?")
        params.append(_normalize_deps(depends_on))
    if type is not None:
        ptype = db.norm_id(type)
        if ptype not in VALID_TYPES:
            return {
                "ok": False,
                "error": "bad_type",
                "message": f"type must be one of {VALID_TYPES} (got {type!r})",
            }
        sets.append("type = ?")
        params.append(ptype)
    if retired_reason is not None:
        sets.append("retired_reason = ?")
        params.append(retired_reason.strip() or None)

    cur = conn.execute(
        f"UPDATE procedures SET {', '.join(sets)} WHERE id = ?",
        (*params, int(proc_id)),
    )
    if cur.rowcount == 0:
        return {"ok": False, "error": "not_found", "message": f"No procedure with id {proc_id}."}
    conn.commit()
    if content is not None:
        row = conn.execute(
            "SELECT title, content FROM procedures WHERE id = ?", (int(proc_id),)
        ).fetchone()
        _embed_proc(conn, int(proc_id), row["title"], row["content"], embedder=embedder)
        note = "content updated; verified_on untouched — run the procedure and call proc_verify to prove it."
    else:
        note = "metadata updated; verified_on untouched."
    return {"ok": True, "id": int(proc_id), "note": note}


def proc_verify(
    conn: sqlite3.Connection,
    proc_id: int,
    ok: bool = True,
    note: str | None = None,
    host: str | None = None,
) -> dict:
    """Stamp the empirical outcome of trying a procedure or testing a constraint.

    `ok=True` stamps `verified_on`; `ok=False` stamps `last_known_negative`.
    This is the only operation (besides initial verified_now save) that updates
    verification freshness.
    """
    v_host = _short_host(host)
    col = "verified_on" if ok else "last_known_negative"
    cur = conn.execute(
        f"UPDATE procedures SET {col} = datetime('now'), verified_host = ?, "
        "updated_at = datetime('now') WHERE id = ?",
        (v_host, int(proc_id)),
    )
    if cur.rowcount == 0:
        return {"ok": False, "error": "not_found", "message": f"No procedure with id {proc_id}."}
    if note and note.strip():
        stamp = time.strftime("%Y-%m-%d", time.gmtime())
        label = "verified" if ok else "still blocked"
        conn.execute(
            "UPDATE procedures SET content = content || char(10) || char(10) || ? WHERE id = ?",
            (f"[{label} {stamp}] {note.strip()}", int(proc_id)),
        )
    conn.commit()
    return {"ok": True, "id": int(proc_id), "stamped": col, "verified_host": v_host}


def _semantic_proc_search(
    conn: sqlite3.Connection,
    query: str,
    k: int,
    namespace: str | None,
    embedder: emb_mod.Embedder,
) -> list[dict]:
    where = "1=1"
    params: list = []
    if namespace:
        where = "(p.namespace IS NULL OR LOWER(p.namespace) = ?)"
        params.append(db.norm_id(namespace))

    rows = conn.execute(
        f"SELECT {', '.join('p.' + c for c in _COLS)}, e.embedding "
        "FROM procedures p JOIN proc_embeddings e ON e.proc_id = p.id "
        f"WHERE {where}",
        params,
    ).fetchall()
    if not rows:
        return []

    qvec = embedder.embed_one(query)
    expected_bytes = emb_mod.vec_dim(qvec) * 4
    cands: list[dict] = []
    vecs: list = []
    for r in rows:
        blob = r[len(_COLS)]
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != expected_bytes:
            continue
        cands.append(_row_dict(r[: len(_COLS)]))
        vecs.append(emb_mod.decode_blob(blob))
    if not cands:
        return []

    sims = emb_mod.batch_dots(vecs, qvec)
    # MMR with lambda=0.5 over procedures
    lam = 0.5
    n = len(cands)
    target = min(int(k), n)
    selected: list[int] = []
    selected_set: set[int] = set()
    max_sim_to_sel = [float("-inf")] * n

    while len(selected) < target:
        best_score = float("-inf")
        best_i = -1
        for i in range(n):
            if i in selected_set:
                continue
            pen = 0.0 if max_sim_to_sel[i] == float("-inf") else max_sim_to_sel[i]
            score = lam * sims[i] - (1.0 - lam) * pen
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        selected.append(best_i)
        selected_set.add(best_i)
        picked_vec = vecs[best_i]
        dots = emb_mod.batch_dots(vecs, picked_vec)
        for i in range(n):
            if dots[i] > max_sim_to_sel[i]:
                max_sim_to_sel[i] = dots[i]

    out: list[dict] = []
    for i in selected:
        h = dict(cands[i])
        h["sim"] = round(float(sims[i]), 4)
        out.append(h)
    return out


def proc_ask(
    conn: sqlite3.Connection,
    query: str,
    k: int = 5,
    namespace: str | None = None,
    min_sim: float | None = None,
    near_sim: float | None = None,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Ask the procedural bag how to do something. Never returns bare emptiness.

    Hits below `min_sim` trigger an explicit loud miss (`miss: True`) so an absent
    record never masquerades as clearance or impossibility. Sub-threshold neighbors
    above `near_sim` are demoted to title + freshness only (never content).
    """
    emb = embedder or emb_mod.get_embedder()
    env_min = os.environ.get("SMART_MEMORY_PROC_MIN_SIM")
    env_near = os.environ.get("SMART_MEMORY_PROC_NEAR_SIM")
    floor = float(min_sim) if min_sim is not None else (float(env_min) if env_min else emb.proc_min_sim)
    near_floor = float(near_sim) if near_sim is not None else (float(env_near) if env_near else emb.proc_near_sim)

    raw = _semantic_proc_search(conn, query, k=k, namespace=namespace, embedder=emb)
    _attach_per_host_failures(conn, raw)

    hits = [h for h in raw if h["sim"] >= floor]
    if not hits:
        out: dict = {
            "miss": True,
            "min_sim": floor,
            "message": (
                "Nothing recorded for this — you are the first to ask. "
                "That is NOT evidence it cannot be done, and not clearance either. "
                "Once you work it out (or hit a real barrier), record it with proc_save "
                "so the next caller starts where you finished."
            ),
        }
        near = [h for h in raw if h["sim"] >= near_floor]
        if near:
            out["nearest_neighbours"] = [
                {
                    "id": h["id"],
                    "title": h["title"],
                    "type": h["type"],
                    "sim": h["sim"],
                    "freshness": freshness_note(h),
                }
                for h in near
            ]
            out["neighbours_note"] = (
                "Below the answer floor — shown as titles and freshness only for orientation; "
                "do not treat as the answer."
            )
        return out

    for h in hits:
        h["freshness"] = freshness_note(h)
        c = h.get("content") or ""
        idx = c.upper().find("USE WHEN")
        if idx >= 0:
            end = c.find("\n", idx)
            h["use_when"] = c[idx : end if end > 0 else None].strip()

    return {
        "miss": False,
        "min_sim": floor,
        "hits": hits,
        "contract": (
            "Freshness is computed at read time. STALE or NEVER-verified entries are leads, "
            "not guarantees — run the procedure and call proc_verify(id) so the next reader "
            "inherits your verification. An old constraint is an invitation to re-test the barrier."
        ),
    }


def proc_list(
    conn: sqlite3.Connection,
    namespace: str | None = None,
    type: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """List procedural entries newest-first with read-time freshness notes."""
    where = "1=1"
    params: list = []
    if namespace:
        where += " AND (namespace IS NULL OR LOWER(namespace) = ?)"
        params.append(db.norm_id(namespace))
    if type:
        where += " AND type = ?"
        params.append(db.norm_id(type))
    rows = conn.execute(
        f"SELECT {', '.join(_COLS)} FROM procedures WHERE {where} ORDER BY id DESC LIMIT ?",
        (*params, max(1, int(limit))),
    ).fetchall()
    out = [_row_dict(r) for r in rows]
    _attach_per_host_failures(conn, out)
    for h in out:
        h["freshness"] = freshness_note(h)
    return out
