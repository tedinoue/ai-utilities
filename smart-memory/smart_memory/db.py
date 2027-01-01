"""SQLite WAL storage, FTS5 indexing, visibility clauses, and chain resolution."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = os.path.join(
    os.path.expanduser("~"), ".local", "share", "smart-memory", "smart_memory.db"
)

VALID_VISIBILITIES = ("public", "namespace", "private")
VALID_MEM_TYPES = ("episodic", "semantic", "procedural")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    namespace TEXT NOT NULL DEFAULT 'default',
    author TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT,
    mem_type TEXT NOT NULL DEFAULT 'episodic',
    importance INTEGER NOT NULL DEFAULT 3,
    session_date TEXT,
    visibility TEXT NOT NULL DEFAULT 'namespace',
    unresolved TEXT,
    untrusted_ctx TEXT,
    decay_rate REAL,
    decayed_weight REAL,
    reinforcement REAL NOT NULL DEFAULT 0.0,
    last_reinforced_at TEXT,
    superseded_by INTEGER REFERENCES memories(id),
    proposed_superseded_by INTEGER REFERENCES memories(id),
    duplicate_of INTEGER REFERENCES memories(id),
    duplicate_marked_at TEXT,
    duplicate_marked_by TEXT,
    retired_at TEXT,
    retired_by TEXT,
    retired_reason TEXT,
    session_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_namespace ON memories(namespace);
CREATE INDEX IF NOT EXISTS idx_memories_author ON memories(author);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
CREATE INDEX IF NOT EXISTS idx_memories_visibility ON memories(visibility);
CREATE INDEX IF NOT EXISTS idx_memories_superseded ON memories(superseded_by);
CREATE INDEX IF NOT EXISTS idx_memories_duplicate_of
    ON memories(duplicate_of) WHERE duplicate_of IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_memories_unresolved
    ON memories(unresolved) WHERE unresolved IS NOT NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    title, content, content=memories, content_rowid=id
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, title, content)
    VALUES (new.id, new.title, new.content);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, title, content)
    VALUES ('delete', old.id, old.title, old.content);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, title, content)
    VALUES ('delete', old.id, old.title, old.content);
    INSERT INTO memories_fts(rowid, title, content)
    VALUES (new.id, new.title, new.content);
END;

CREATE TABLE IF NOT EXISTS memory_embeddings (
    entry_id INTEGER PRIMARY KEY,
    embedding BLOB NOT NULL,
    embedded_at TEXT NOT NULL DEFAULT (datetime('now')),
    model_id TEXT NOT NULL,
    FOREIGN KEY (entry_id) REFERENCES memories(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_memory_embeddings_model
    ON memory_embeddings(model_id);

CREATE TABLE IF NOT EXISTS memory_chunk_embeddings (
    entry_id INTEGER NOT NULL,
    chunk_no INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    model_id TEXT NOT NULL,
    src_hash TEXT NOT NULL DEFAULT '',
    embedded_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (entry_id, chunk_no),
    FOREIGN KEY (entry_id) REFERENCES memories(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS memory_links (
    from_id INTEGER NOT NULL,
    to_id INTEGER NOT NULL,
    owner TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 3.0,
    flags INTEGER NOT NULL DEFAULT 1,
    why TEXT,
    PRIMARY KEY (from_id, to_id, owner)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_memory_links_to ON memory_links(to_id);

CREATE TRIGGER IF NOT EXISTS memories_links_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memory_links WHERE from_id = old.id OR to_id = old.id;
END;

CREATE TABLE IF NOT EXISTS link_queue (
    owner TEXT NOT NULL,
    new_id INTEGER NOT NULL,
    cand_id INTEGER NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (owner, new_id, cand_id)
);
CREATE INDEX IF NOT EXISTS idx_link_queue_cand ON link_queue(cand_id);
CREATE INDEX IF NOT EXISTS idx_link_queue_new ON link_queue(new_id);

CREATE TRIGGER IF NOT EXISTS memories_link_queue_ad AFTER DELETE ON memories BEGIN
    DELETE FROM link_queue WHERE new_id = old.id OR cand_id = old.id;
END;

CREATE TABLE IF NOT EXISTS memory_supersessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stale_id INTEGER NOT NULL,
    superseded_by INTEGER,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    machine INTEGER NOT NULL DEFAULT 0,
    action TEXT NOT NULL CHECK (action IN ('mark', 'propose', 'unmark')),
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_memory_supersessions_pair
    ON memory_supersessions(stale_id, superseded_by);

CREATE TABLE IF NOT EXISTS memory_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL,
    title TEXT,
    content TEXT,
    mem_type TEXT,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'rewrite',
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_memory_history_memory
    ON memory_history(memory_id);

CREATE TRIGGER IF NOT EXISTS memories_history_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memory_history WHERE memory_id = old.id;
END;

CREATE TABLE IF NOT EXISTS dedupe_overrides (
    new_id INTEGER NOT NULL,
    held_id INTEGER NOT NULL,
    actor TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT (datetime('now')),
    reason TEXT NOT NULL,
    PRIMARY KEY (new_id, held_id)
);

CREATE TABLE IF NOT EXISTS dedupe_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    new_id INTEGER NOT NULL,
    held_id INTEGER,
    action TEXT NOT NULL CHECK (action IN ('fold', 'unfold', 'propose')),
    actor TEXT NOT NULL,
    reason TEXT,
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_dedupe_log_new ON dedupe_log(new_id);

CREATE TRIGGER IF NOT EXISTS memories_dedupe_ad AFTER DELETE ON memories BEGIN
    INSERT INTO dedupe_log (new_id, held_id, action, actor, reason)
    SELECT id, old.id, 'unfold', 'delete-trigger', 'held row was deleted'
    FROM memories WHERE duplicate_of = old.id;
    UPDATE memories
    SET duplicate_of = NULL, duplicate_marked_at = NULL, duplicate_marked_by = NULL
    WHERE duplicate_of = old.id;
END;

CREATE TABLE IF NOT EXISTS memory_deletions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL,
    deleted_at TEXT NOT NULL DEFAULT (datetime('now')),
    namespace TEXT,
    author TEXT,
    created_at TEXT,
    content_chars INTEGER,
    actor TEXT,
    content_sha256 TEXT
);

CREATE TRIGGER IF NOT EXISTS memories_log_delete AFTER DELETE ON memories BEGIN
    INSERT INTO memory_deletions (memory_id, namespace, author, created_at, content_chars)
    VALUES (old.id, old.namespace, old.author, old.created_at, length(old.content));
END;

CREATE TABLE IF NOT EXISTS procedures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    author TEXT NOT NULL,
    namespace TEXT,
    type TEXT NOT NULL DEFAULT 'procedure',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    depends_on TEXT,
    verified_on TEXT,
    deps_checked_on TEXT,
    last_known_negative TEXT,
    retired_reason TEXT,
    verified_host TEXT,
    deps_checked_host TEXT
);
CREATE INDEX IF NOT EXISTS idx_proc_type ON procedures(type);
CREATE INDEX IF NOT EXISTS idx_proc_namespace ON procedures(namespace);

CREATE TABLE IF NOT EXISTS proc_embeddings (
    proc_id INTEGER PRIMARY KEY REFERENCES procedures(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    embedded_at TEXT NOT NULL DEFAULT (datetime('now')),
    model_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proc_dep_checks (
    proc_id INTEGER NOT NULL REFERENCES procedures(id) ON DELETE CASCADE,
    host TEXT NOT NULL,
    dep TEXT NOT NULL,
    status TEXT NOT NULL,
    target TEXT,
    counts TEXT,
    checked_at_utc TEXT NOT NULL,
    PRIMARY KEY (proc_id, host, dep)
);
CREATE INDEX IF NOT EXISTS idx_dep_checks_host ON proc_dep_checks(host);
CREATE INDEX IF NOT EXISTS idx_dep_checks_proc ON proc_dep_checks(proc_id);
"""


def resolve_db_path(db_path: str | os.PathLike | None = None) -> str:
    """Return the active SQLite database path."""
    if db_path is not None:
        return os.path.expanduser(str(db_path))
    env = os.environ.get("SMART_MEMORY_DB", "").strip()
    if env:
        return os.path.expanduser(env)
    return DEFAULT_DB_PATH


def get_db(db_path: str | os.PathLike | None = None) -> sqlite3.Connection:
    """Open a WAL-mode SQLite connection with foreign keys and busy timeout."""
    path = resolve_db_path(db_path)
    if path != ":memory:" and not path.startswith("file:"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(conn_or_path: sqlite3.Connection | str | os.PathLike | None = None) -> None:
    """Initialize all SMART tables, indexes, FTS5 virtual table, and triggers."""
    if isinstance(conn_or_path, sqlite3.Connection):
        conn_or_path.executescript(SCHEMA_SQL)
        conn_or_path.commit()
        return
    conn = get_db(conn_or_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


# ---------- Identity & Visibility helpers ----------


def norm_id(value: str | None) -> str:
    """Normalize an identifier (author, namespace, actor) to trimmed lowercase."""
    return (value or "").strip().lower()


def author_tokens(author_field: str | None) -> set[str]:
    """Parse comma-separated authors into a normalized set."""
    return {norm_id(part) for part in (author_field or "").split(",") if norm_id(part)}


def canonical_authors(author_field: str) -> str:
    """Normalize comma-separated authors preserving unique order."""
    seen: list[str] = []
    for part in (author_field or "").split(","):
        p = norm_id(part)
        if p and p not in seen:
            seen.append(p)
    return ",".join(seen)


def is_author(row_author: str | None, caller: str | None) -> bool:
    """True when `caller` is one of the row's authors."""
    c = norm_id(caller)
    return bool(c and c in author_tokens(row_author))


def visible_clause(
    alias: str,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
) -> tuple[str, list]:
    """Return a SQL AND-clause implementing 3-tier courtesy visibility.

    Default reads (`include_private=False`) see:
      - `visibility = 'public'`
      - `visibility = 'namespace'` when `namespace` matches `caller_namespace`
      - `visibility = 'private'` when `caller` is among the row's authors

    `include_private=True` lifts the courtesy filter transparently.
    """
    if include_private:
        return "", []
    p = f"{alias}." if alias else ""
    parts = [f"{p}visibility = 'public'"]
    params: list = []
    ns = norm_id(caller_namespace)
    if ns:
        parts.append(f"({p}visibility = 'namespace' AND LOWER({p}namespace) = ?)")
        params.append(ns)
    who = norm_id(caller)
    if who:
        # Comma-bounded match so 'al' never matches 'alice'.
        parts.append(
            f"({p}visibility = 'private' AND (',' || LOWER(REPLACE(COALESCE({p}author,''), ' ', '')) || ',') LIKE ?)"
        )
        params.append(f"%,{who},%")
    return f" AND ({' OR '.join(parts)})", params


def can_read_row(
    conn: sqlite3.Connection,
    memory_id: int,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
) -> bool:
    """True if `memory_id` exists and passes the courtesy visibility rule."""
    vs, vp = visible_clause("", caller, caller_namespace, include_private=include_private)
    row = conn.execute(
        f"SELECT 1 FROM memories WHERE id = ?{vs}", [int(memory_id)] + vp
    ).fetchone()
    return row is not None


def live_clause(alias: str = "") -> str:
    """SQL AND-clause excluding retired rows."""
    p = f"{alias}." if alias else ""
    return f" AND {p}retired_at IS NULL"


def held_clause(alias: str = "") -> str:
    """SQL AND-clause excluding retired and duplicate-folded rows."""
    p = f"{alias}." if alias else ""
    return f" AND {p}retired_at IS NULL AND {p}duplicate_of IS NULL"


def stand_in_clause(
    alias: str,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
) -> tuple[str, list]:
    """SQL AND-clause for a supersession stand-in: live, non-folded, non-superseded, visible."""
    p = f"{alias}." if alias else ""
    vs, vp = visible_clause(alias, caller, caller_namespace, include_private=include_private)
    return f"{held_clause(alias)} AND {p}superseded_by IS NULL{vs}", vp


# ---------- Supersession chain resolution ----------


class ChainTips:
    """Memoized, cycle-safe resolver from any superseded memory ID to its current truth."""

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn
        self._cache: dict[int, int | None] = {}

    def __call__(self, mem_id: int) -> int | None:
        if mem_id in self._cache:
            return self._cache[mem_id]
        seen: list[int] = []
        seen_set: set[int] = set()
        cur: int | None = mem_id
        while cur is not None:
            if cur in self._cache:
                tip = self._cache[cur]
                for x in seen:
                    self._cache[x] = tip
                return tip
            if cur in seen_set:
                for x in seen:
                    self._cache[x] = None
                return None
            seen.append(cur)
            seen_set.add(cur)
            row = self._conn.execute(
                "SELECT superseded_by FROM memories WHERE id = ?", (cur,)
            ).fetchone()
            if row is None:
                for x in seen:
                    self._cache[x] = None
                return None
            nxt = row[0]
            if nxt is None:
                for x in seen:
                    self._cache[x] = cur
                return cur
            cur = nxt
        return None


def superseded_of(conn: sqlite3.Connection, ids: list[int]) -> set[int]:
    """Return the subset of `ids` that currently have `superseded_by IS NOT NULL`."""
    clean = sorted({int(i) for i in ids if i is not None})
    if not clean:
        return set()
    out: set[int] = set()
    for start in range(0, len(clean), 900):
        part = clean[start : start + 900]
        rows = conn.execute(
            f"SELECT id FROM memories WHERE superseded_by IS NOT NULL AND id IN ({','.join('?' * len(part))})",
            part,
        ).fetchall()
        out.update(r[0] for r in rows)
    return out


def walk_supersession(conn: sqlite3.Connection, stale_id: int) -> list[dict]:
    """Walk the supersession chain starting from `stale_id`, returning each successor step."""
    chain: list[dict] = []
    seen: set[int] = {stale_id}
    cur = stale_id
    while True:
        row = conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (cur,)
        ).fetchone()
        if row is None or row[0] is None:
            break
        nxt = int(row[0])
        if nxt in seen:
            break
        seen.add(nxt)
        target = conn.execute(
            "SELECT id, title, namespace, author, created_at, session_date FROM memories WHERE id = ?",
            (nxt,),
        ).fetchone()
        if target is None:
            break
        log = conn.execute(
            "SELECT actor, reason, at FROM memory_supersessions "
            "WHERE stale_id = ? AND superseded_by = ? AND action = 'mark' "
            "ORDER BY id DESC LIMIT 1",
            (cur, nxt),
        ).fetchone()
        step = {
            "id": target["id"],
            "title": target["title"],
            "namespace": target["namespace"],
            "author": target["author"],
            "created_at": target["created_at"],
            "session_date": target["session_date"],
        }
        if log is not None:
            step["marked_by"] = log["actor"]
            step["reason"] = log["reason"]
            step["marked_at"] = log["at"]
        chain.append(step)
        cur = nxt
    return chain


def parse_id(value) -> int:
    """Parse a positive 62-bit integer memory ID or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"{value!r} is not a memory id")
    i = int(value)
    if not (0 < i < (1 << 62)):
        raise ValueError(f"{value!r} is not a memory id")
    return i
