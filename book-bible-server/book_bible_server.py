"""Book Bible MCP Server — Structured continuity database for fiction and worldbuilding.

Exposes a local SQLite + FTS5 database over the Model Context Protocol (MCP)
for tracking characters, locations, technologies, plot threads, timeline events,
structured attributes, relationship graphs, chapter provenance, and edit history
across one or more creative projects.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DEFAULT_DB_PATH = str(
    Path.home() / ".local" / "share" / "book-bible" / "bible.db"
)
DEFAULT_PROJECT_NAME = "default"

VALID_STATUSES = frozenset({"confirmed", "unverified", "deprecated", "retconned"})
VALID_CATEGORIES = frozenset(
    {
        "character",
        "location",
        "technology",
        "timeline_event",
        "plot_thread",
        "world_rule",
        "theme",
        "editorial_rule",
        "organization",
        "artifact",
    }
)

_configured_db_path: str | None = None
_configured_default_project: str | None = None
_initialized_dbs: set[str] = set()

mcp = FastMCP("book-bible")


# ---------------------------------------------------------------------------
# Configuration & Database Lifecycle
# ---------------------------------------------------------------------------


def now_utc() -> str:
    """Return current UTC timestamp in sortable ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_db_path(path: str | None) -> None:
    """Override the database path programmatically (used by CLI and tests)."""
    global _configured_db_path
    _configured_db_path = str(path) if path is not None else None


def get_db_path() -> str:
    """Resolve the active SQLite database path.

    Precedence:
      1. Explicit CLI ``--db`` / ``set_db_path()`` override
      2. ``BOOK_BIBLE_DB`` environment variable
      3. ``BOOK_BIBLE_DB_PATH`` environment variable (compatibility alias)
      4. ``~/.local/share/book-bible/bible.db``
    """
    if _configured_db_path:
        return _configured_db_path
    env_path = os.environ.get("BOOK_BIBLE_DB") or os.environ.get("BOOK_BIBLE_DB_PATH")
    if env_path:
        return os.path.expanduser(env_path)
    return DEFAULT_DB_PATH


def set_default_project(project: str | None) -> None:
    """Override the default project ID programmatically."""
    global _configured_default_project
    _configured_default_project = project


def get_default_project() -> str:
    """Resolve the default project ID when a tool call omits ``project``."""
    if _configured_default_project:
        return _configured_default_project
    return os.environ.get("BOOK_BIBLE_DEFAULT_PROJECT") or DEFAULT_PROJECT_NAME


def _resolve_project(project: str | None) -> str:
    return project.strip() if project and project.strip() else get_default_project()


def _open_connection(path: str) -> sqlite3.Connection:
    if path != ":memory:":
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT,
    created_at TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL REFERENCES projects(id),
    category TEXT NOT NULL,
    name TEXT NOT NULL,
    summary TEXT,
    detail TEXT,
    status TEXT DEFAULT 'confirmed',
    created_at TEXT,
    updated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_entries_project_category ON entries(project_id, category);
CREATE INDEX IF NOT EXISTS idx_entries_project_name ON entries(project_id, name);

CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    name, summary, detail, content=entries, content_rowid=id
);

CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, name, summary, detail)
    VALUES (new.id, new.name, new.summary, new.detail);
END;

CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, name, summary, detail)
    VALUES ('delete', old.id, old.name, old.summary, old.detail);
END;

CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, name, summary, detail)
    VALUES ('delete', old.id, old.name, old.summary, old.detail);
    INSERT INTO entries_fts(rowid, name, summary, detail)
    VALUES (new.id, new.name, new.summary, new.detail);
END;

CREATE TABLE IF NOT EXISTS attributes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    status TEXT DEFAULT 'confirmed',
    created_at TEXT,
    updated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_attributes_entry_key ON attributes(entry_id, key);

CREATE TABLE IF NOT EXISTS relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id_a INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    entry_id_b INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    relationship_type TEXT NOT NULL,
    description TEXT,
    created_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_relationships_a ON relationships(entry_id_a);
CREATE INDEX IF NOT EXISTS idx_relationships_b ON relationships(entry_id_b);

CREATE TABLE IF NOT EXISTS chapter_refs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    attribute_id INTEGER REFERENCES attributes(id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(id),
    chapter_number INTEGER,
    chapter_title TEXT,
    context TEXT,
    page_or_section TEXT,
    created_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_chapter_refs_project_chapter ON chapter_refs(project_id, chapter_number);
CREATE INDEX IF NOT EXISTS idx_chapter_refs_entry ON chapter_refs(entry_id);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    tag TEXT NOT NULL,
    UNIQUE(entry_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_tags_tag ON tags(tag);
CREATE INDEX IF NOT EXISTS idx_tags_entry ON tags(entry_id);

CREATE TABLE IF NOT EXISTS change_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL REFERENCES projects(id),
    entry_id INTEGER REFERENCES entries(id) ON DELETE SET NULL,
    entry_name TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    field TEXT,
    old_value TEXT,
    new_value TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_change_log_project_time ON change_log(project_id, created_at);
CREATE INDEX IF NOT EXISTS idx_change_log_entry ON change_log(entry_id);
"""


def init_db(db_path: str | None = None) -> str:
    """Initialize the Book Bible SQLite schema if not already present.

    Returns the resolved database path.
    """
    path = db_path or get_db_path()
    conn = _open_connection(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    if path != ":memory:":
        _initialized_dbs.add(os.path.abspath(path))
    return path


def get_db(db_path: str | None = None) -> sqlite3.Connection:
    """Open a connection to the configured database, initializing schema on first use."""
    path = db_path or get_db_path()
    abs_path = os.path.abspath(path) if path != ":memory:" else path
    if abs_path not in _initialized_dbs or (path != ":memory:" and not os.path.exists(path)):
        init_db(path)
    return _open_connection(path)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _row_to_dict(row: sqlite3.Row) -> dict:
    return dict(row)


def _rows_to_list(rows: list[sqlite3.Row]) -> list[dict]:
    return [dict(r) for r in rows]


def _validate_status(status: str) -> str | None:
    if status not in VALID_STATUSES:
        allowed = ", ".join(sorted(VALID_STATUSES))
        return f"Invalid status '{status}'. Must be one of: {allowed}"
    return None


def _ensure_project(conn: sqlite3.Connection, project_id: str, ts: str) -> None:
    """Create a project row automatically if it does not yet exist."""
    existing = conn.execute(
        "SELECT id FROM projects WHERE id = ?", (project_id,)
    ).fetchone()
    if not existing:
        title = project_id.replace("-", " ").replace("_", " ").title()
        conn.execute(
            "INSERT INTO projects (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (project_id, title, ts, ts),
        )


def _record_change(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    entry_id: int | None,
    entry_name: str,
    action: str,
    target_type: str,
    field: str | None = None,
    old_value: str | None = None,
    new_value: str | None = None,
    ts: str | None = None,
) -> None:
    conn.execute(
        """INSERT INTO change_log
           (project_id, entry_id, entry_name, action, target_type, field, old_value, new_value, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            project_id,
            entry_id,
            entry_name,
            action,
            target_type,
            field,
            old_value,
            new_value,
            ts or now_utc(),
        ),
    )


def _resolve_entry(
    conn: sqlite3.Connection,
    name: str,
    project: str,
    *,
    include_deprecated: bool = False,
) -> sqlite3.Row | None:
    """Find an entry by name within a project.

    Resolution order:
      1. Exact match (non-deprecated)
      2. Case-insensitive exact match (non-deprecated)
      3. Substring match ordered by shortest name (non-deprecated)
      4. If ``include_deprecated`` is True, repeat 1-3 including deprecated rows
    """
    tiers = [False, True] if include_deprecated else [False]
    for allow_dep in tiers:
        dep_clause = "" if allow_dep else " AND status != 'deprecated'"
        row = conn.execute(
            f"SELECT * FROM entries WHERE name = ? AND project_id = ?{dep_clause}",
            (name, project),
        ).fetchone()
        if row:
            return row
        row = conn.execute(
            f"SELECT * FROM entries WHERE LOWER(name) = LOWER(?) AND project_id = ?{dep_clause}",
            (name, project),
        ).fetchone()
        if row:
            return row
        row = conn.execute(
            f"SELECT * FROM entries WHERE name LIKE ? AND project_id = ?{dep_clause} "
            "ORDER BY LENGTH(name) ASC, id ASC",
            (f"%{name}%", project),
        ).fetchone()
        if row:
            return row
    return None


def _get_attributes(conn: sqlite3.Connection, entry_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT key, value, status FROM attributes WHERE entry_id = ? ORDER BY key, id",
        (entry_id,),
    ).fetchall()
    return _rows_to_list(rows)


def _get_tags(conn: sqlite3.Connection, entry_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT tag FROM tags WHERE entry_id = ? ORDER BY tag", (entry_id,)
    ).fetchall()
    return [r["tag"] for r in rows]


def _get_chapter_refs(conn: sqlite3.Connection, entry_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT chapter_number, chapter_title, context, page_or_section
           FROM chapter_refs WHERE entry_id = ? ORDER BY chapter_number, id""",
        (entry_id,),
    ).fetchall()
    return _rows_to_list(rows)


def _get_relationships_for(conn: sqlite3.Connection, entry_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT r.relationship_type, r.description,
                  e.name AS related_name, e.category AS related_category, e.id AS related_id
           FROM relationships r
           JOIN entries e ON e.id = CASE WHEN r.entry_id_a = ? THEN r.entry_id_b ELSE r.entry_id_a END
           WHERE r.entry_id_a = ? OR r.entry_id_b = ?
           ORDER BY r.id""",
        (entry_id, entry_id, entry_id),
    ).fetchall()
    return _rows_to_list(rows)


def _entry_quick(conn: sqlite3.Connection, entry: sqlite3.Row) -> dict:
    d = _row_to_dict(entry)
    d["attributes"] = _get_attributes(conn, entry["id"])
    d["tags"] = _get_tags(conn, entry["id"])
    rels = _get_relationships_for(conn, entry["id"])
    d["relationships"] = [
        {"name": r["related_name"], "type": r["relationship_type"]} for r in rels
    ]
    return d


def _entry_full(conn: sqlite3.Connection, entry: sqlite3.Row) -> dict:
    d = _row_to_dict(entry)
    d["attributes"] = _get_attributes(conn, entry["id"])
    d["tags"] = _get_tags(conn, entry["id"])
    d["relationships"] = _get_relationships_for(conn, entry["id"])
    d["chapter_refs"] = _get_chapter_refs(conn, entry["id"])
    return d


def _build_fts_query(query: str) -> str:
    """Escape query tokens for FTS5 and join with OR so multi-word queries match any term."""
    tokens = [tok.strip() for tok in query.split() if tok.strip()]
    if not tokens:
        return ""
    return " OR ".join('"' + tok.replace('"', '""') + '"' for tok in tokens)


# ---------------------------------------------------------------------------
# Project Management Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def bible_create_project(
    project_id: str,
    title: str | None = None,
    description: str | None = None,
) -> str:
    """Create a project or update its title and description.

    Projects are also created automatically when ``bible_add_entry`` references a
    new project ID; this tool lets you set explicit metadata upfront or later.

    Args:
        project_id: Stable slug identifier (e.g., "meridian", "iron-harbor")
        title: Human-readable title (defaults to title-cased project_id)
        description: Optional short description of the work or series
    """
    pid = project_id.strip()
    if not pid:
        return json.dumps({"success": False, "message": "project_id cannot be empty"})

    ts = now_utc()
    resolved_title = title.strip() if title and title.strip() else pid.replace("-", " ").replace("_", " ").title()

    conn = get_db()
    try:
        existing = conn.execute(
            "SELECT id, title, description FROM projects WHERE id = ?", (pid,)
        ).fetchone()
        if existing:
            new_title = title.strip() if title and title.strip() else existing["title"]
            new_desc = description if description is not None else existing["description"]
            conn.execute(
                "UPDATE projects SET title = ?, description = ?, updated_at = ? WHERE id = ?",
                (new_title, new_desc, ts, pid),
            )
            conn.commit()
            return json.dumps(
                {
                    "success": True,
                    "created": False,
                    "project": {
                        "id": pid,
                        "title": new_title,
                        "description": new_desc,
                    },
                    "message": f"Project '{pid}' updated",
                }
            )

        conn.execute(
            """INSERT INTO projects (id, title, description, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (pid, resolved_title, description, ts, ts),
        )
        conn.commit()
        return json.dumps(
            {
                "success": True,
                "created": True,
                "project": {
                    "id": pid,
                    "title": resolved_title,
                    "description": description,
                },
                "message": f"Project '{pid}' created",
            }
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Query Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def bible_lookup(
    name: str,
    project: str | None = None,
    depth: str = "quick",
    include_deprecated: bool = False,
) -> str:
    """Look up a book bible entry by name. Supports exact and substring matching.

    Args:
        name: Entry name to look up (e.g., "Dr. Elena Vance", "Meridian Station")
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
        depth: "quick" for summary + attributes + tags + brief relationships,
               "full" for everything including detailed relationships and chapter refs
        include_deprecated: Set True to also match deprecated entries
    """
    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry = _resolve_entry(
            conn, name, proj, include_deprecated=include_deprecated
        )
        if not entry:
            return json.dumps(
                {"found": False, "message": f"No entry found for '{name}' in '{proj}'"}
            )

        result = _entry_full(conn, entry) if depth == "full" else _entry_quick(conn, entry)
        return json.dumps({"found": True, "entry": result}, indent=2)
    finally:
        conn.close()


@mcp.tool()
def bible_search(
    query: str,
    project: str | None = None,
    category: str | None = None,
    status: str | None = None,
    tags: str | None = None,
    limit: int = 20,
) -> str:
    """Full-text search across entries (name, summary, detail) via SQLite FTS5.

    Args:
        query: Search terms (multi-word queries match entries containing any term)
        project: Filter by project ID
        category: Filter by category (character, location, technology, etc.)
        status: Filter by status (confirmed, unverified, deprecated, retconned)
        tags: Comma-separated tags to filter by (entry must match at least one)
        limit: Maximum number of results (default 20)
    """
    fts_query = _build_fts_query(query)
    if not fts_query:
        return json.dumps({"count": 0, "results": []}, indent=2)

    conn = get_db()
    try:
        sql = """
            SELECT e.* FROM entries e
            JOIN entries_fts fts ON e.id = fts.rowid
            WHERE entries_fts MATCH ?
        """
        params: list = [fts_query]

        if project:
            sql += " AND e.project_id = ?"
            params.append(project)
        if category:
            sql += " AND e.category = ?"
            params.append(category)
        if status:
            sql += " AND e.status = ?"
            params.append(status)

        sql += " ORDER BY rank"
        if not tags:
            sql += " LIMIT ?"
            params.append(limit)

        rows = conn.execute(sql, params).fetchall()
        results = []
        tag_filter = (
            {t.strip().lower() for t in tags.split(",") if t.strip()} if tags else None
        )
        for row in rows:
            entry_tags = _get_tags(conn, row["id"])
            if tag_filter and not any(tg.lower() in tag_filter for tg in entry_tags):
                continue
            d = _row_to_dict(row)
            d["tags"] = entry_tags
            results.append(d)
            if len(results) >= limit:
                break

        return json.dumps({"count": len(results), "results": results}, indent=2)
    finally:
        conn.close()


@mcp.tool()
def bible_chapter(chapter_number: int, project: str | None = None) -> str:
    """Get all entries and facts established in a specific chapter.

    Args:
        chapter_number: Chapter number to inspect
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
    """
    proj = _resolve_project(project)
    conn = get_db()
    try:
        rows = conn.execute(
            """SELECT cr.context, cr.page_or_section, cr.chapter_title, cr.attribute_id,
                      e.id AS entry_id, e.name, e.category,
                      a.key AS attr_key, a.value AS attr_value
               FROM chapter_refs cr
               JOIN entries e ON e.id = cr.entry_id
               LEFT JOIN attributes a ON a.id = cr.attribute_id
               WHERE cr.project_id = ? AND cr.chapter_number = ?
               ORDER BY e.name, cr.id""",
            (proj, chapter_number),
        ).fetchall()

        entries: dict[int, dict] = {}
        for row in rows:
            eid = row["entry_id"]
            if eid not in entries:
                entries[eid] = {
                    "name": row["name"],
                    "category": row["category"],
                    "chapter_title": row["chapter_title"],
                    "facts": [],
                }
            fact: dict = {
                "context": row["context"],
                "page_or_section": row["page_or_section"],
            }
            if row["attr_key"]:
                fact["attribute"] = {row["attr_key"]: row["attr_value"]}
            entries[eid]["facts"].append(fact)

        return json.dumps(
            {
                "chapter": chapter_number,
                "project": proj,
                "entries": list(entries.values()),
            },
            indent=2,
        )
    finally:
        conn.close()


@mcp.tool()
def bible_threads(status: str = "open", project: str | None = None) -> str:
    """Get plot threads with their status, tags, and source chapters.

    Args:
        status: "open" (confirmed/unverified), "resolved" (deprecated), or "all"
        project: Filter by project ID (omit for all projects)
    """
    conn = get_db()
    try:
        sql = "SELECT * FROM entries WHERE category = 'plot_thread'"
        params: list = []

        if status == "open":
            sql += " AND status IN ('confirmed', 'unverified')"
        elif status == "resolved":
            sql += " AND status = 'deprecated'"

        if project:
            sql += " AND project_id = ?"
            params.append(project)

        sql += " ORDER BY created_at, id"
        rows = conn.execute(sql, params).fetchall()

        results = []
        for row in rows:
            d = _row_to_dict(row)
            d["chapter_refs"] = _get_chapter_refs(conn, row["id"])
            d["tags"] = _get_tags(conn, row["id"])
            results.append(d)

        return json.dumps({"count": len(results), "threads": results}, indent=2)
    finally:
        conn.close()


@mcp.tool()
def bible_timeline(
    start_date: str | None = None,
    end_date: str | None = None,
    project: str | None = None,
    chapter_start: int | None = None,
    chapter_end: int | None = None,
) -> str:
    """Query timeline events ordered chronologically by story date, chapter, then creation time.

    Args:
        start_date: Inclusive lower bound on each event's "date" attribute (ISO string, e.g., "2148-01-01")
        end_date: Inclusive upper bound on each event's "date" attribute
        project: Filter by project ID
        chapter_start: Filter to events linked to chapters >= chapter_start
        chapter_end: Filter to events linked to chapters <= chapter_end
    """
    conn = get_db()
    try:
        sql = "SELECT e.* FROM entries e WHERE e.category = 'timeline_event'"
        params: list = []

        if project:
            sql += " AND e.project_id = ?"
            params.append(project)

        if chapter_start is not None or chapter_end is not None:
            sql += " AND e.id IN (SELECT entry_id FROM chapter_refs WHERE 1=1"
            if chapter_start is not None:
                sql += " AND chapter_number >= ?"
                params.append(chapter_start)
            if chapter_end is not None:
                sql += " AND chapter_number <= ?"
                params.append(chapter_end)
            sql += ")"

        sql += " ORDER BY e.created_at, e.id"
        rows = conn.execute(sql, params).fetchall()

        results = []
        for row in rows:
            d = _row_to_dict(row)
            d["chapter_refs"] = _get_chapter_refs(conn, row["id"])
            d["attributes"] = _get_attributes(conn, row["id"])
            results.append(d)

        if start_date or end_date:
            filtered = []
            for r in results:
                date_attr = next(
                    (a["value"] for a in r["attributes"] if a["key"] == "date"), None
                )
                if date_attr is None:
                    continue
                if start_date and date_attr < start_date:
                    continue
                if end_date and date_attr > end_date:
                    continue
                filtered.append(r)
            results = filtered

        def _sort_key(item: dict) -> tuple[str, int, str, int]:
            date_val = next(
                (a["value"] for a in item["attributes"] if a["key"] == "date"),
                "9999-99-99",
            )
            chapters = [
                cr["chapter_number"]
                for cr in item["chapter_refs"]
                if cr.get("chapter_number") is not None
            ]
            first_ch = min(chapters) if chapters else 999999
            return (date_val, first_ch, item.get("created_at") or "", item["id"])

        results.sort(key=_sort_key)
        return json.dumps({"count": len(results), "events": results}, indent=2)
    finally:
        conn.close()


@mcp.tool()
def bible_relationships(
    name: str,
    relationship_type: str | None = None,
    depth: int = 1,
    project: str | None = None,
) -> str:
    """Query the relationship graph starting from an entry.

    Args:
        name: Entry name to inspect
        relationship_type: Optional filter (e.g., "created_by", "colleague_of")
        depth: Traversal depth, 1 or 2 hops (default 1)
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
    """
    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry = _resolve_entry(conn, name, proj)
        if not entry:
            return json.dumps(
                {"found": False, "message": f"No entry found for '{name}' in '{proj}'"}
            )

        rels = _get_relationships_for(conn, entry["id"])
        if relationship_type:
            rels = [r for r in rels if r["relationship_type"] == relationship_type]

        if depth >= 2:
            second_hop = []
            seen_ids = {entry["id"]}
            for r in rels:
                seen_ids.add(r["related_id"])
            for r in rels:
                hop2 = _get_relationships_for(conn, r["related_id"])
                for h in hop2:
                    if h["related_id"] in seen_ids:
                        continue
                    if relationship_type and h["relationship_type"] != relationship_type:
                        continue
                    seen_ids.add(h["related_id"])
                    h_copy = dict(h)
                    h_copy["via"] = r["related_name"]
                    second_hop.append(h_copy)
            rels = rels + second_hop

        return json.dumps(
            {
                "found": True,
                "entry": entry["name"],
                "relationships": rels,
                "count": len(rels),
            },
            indent=2,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Write Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def bible_add_entry(
    project: str,
    category: str,
    name: str,
    summary: str | None = None,
    detail: str | None = None,
    status: str = "confirmed",
    tags: str | None = None,
) -> str:
    """Create a new book bible entry. Auto-registers the project if it does not exist.

    Args:
        project: Project ID (e.g., "meridian", "iron-harbor")
        category: Entry type (character, location, technology, timeline_event,
                  plot_thread, world_rule, theme, editorial_rule, organization, artifact)
        name: Primary identifier (e.g., "Dr. Elena Vance", "Observatory Deck 4")
        summary: 1-3 sentence quick-reference overview
        detail: Full canonical description and background notes
        status: confirmed, unverified, deprecated, or retconned (default "confirmed")
        tags: Optional comma-separated tags (e.g., "act_1, orbital_arc")
    """
    err = _validate_status(status)
    if err:
        return json.dumps({"success": False, "message": err})

    proj = _resolve_project(project)
    conn = get_db()
    try:
        existing = conn.execute(
            "SELECT id, name FROM entries WHERE name = ? AND project_id = ?",
            (name, proj),
        ).fetchone()
        if existing:
            return json.dumps(
                {
                    "success": False,
                    "message": (
                        f"Entry '{name}' already exists in '{proj}' "
                        f"(id={existing['id']}). Use bible_update_entry instead."
                    ),
                }
            )

        ts = now_utc()
        _ensure_project(conn, proj, ts)

        cursor = conn.execute(
            """INSERT INTO entries
               (project_id, category, name, summary, detail, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (proj, category, name, summary, detail, status, ts, ts),
        )
        entry_id = cursor.lastrowid

        if tags:
            for tag in [t.strip() for t in tags.split(",") if t.strip()]:
                conn.execute(
                    "INSERT OR IGNORE INTO tags (entry_id, tag) VALUES (?, ?)",
                    (entry_id, tag),
                )

        _record_change(
            conn,
            project_id=proj,
            entry_id=entry_id,
            entry_name=name,
            action="create",
            target_type="entry",
            field="category",
            old_value=None,
            new_value=category,
            ts=ts,
        )

        conn.commit()
        return json.dumps(
            {
                "success": True,
                "id": entry_id,
                "project": proj,
                "message": f"Entry created: '{name}' ({category}) in '{proj}'",
            }
        )
    finally:
        conn.close()


@mcp.tool()
def bible_update_entry(
    name: str,
    project: str | None = None,
    summary: str | None = None,
    detail: str | None = None,
    status: str | None = None,
    new_name: str | None = None,
) -> str:
    """Update an existing entry's summary, detail, status, or name, logging field diffs.

    Args:
        name: Current entry name
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
        summary: New summary (omit to keep current)
        detail: New detail (omit to keep current)
        status: New status: confirmed, unverified, deprecated, or retconned
        new_name: Rename the entry (omit to keep current)
    """
    if status is not None:
        err = _validate_status(status)
        if err:
            return json.dumps({"success": False, "message": err})

    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry = _resolve_entry(conn, name, proj, include_deprecated=True)
        if not entry:
            return json.dumps(
                {"success": False, "message": f"No entry found for '{name}' in '{proj}'"}
            )

        changes: list[tuple[str, str | None, str | None]] = []
        updates = []
        params: list = []

        field_map = [
            ("summary", summary),
            ("detail", detail),
            ("status", status),
            ("name", new_name),
        ]
        for col, new_val in field_map:
            if new_val is not None:
                updates.append(f"{col} = ?")
                params.append(new_val)
                changes.append((col, entry[col], new_val))

        if not updates:
            return json.dumps({"success": False, "message": "No fields to update"})

        ts = now_utc()
        updates.append("updated_at = ?")
        params.append(ts)
        params.append(entry["id"])

        conn.execute(f"UPDATE entries SET {', '.join(updates)} WHERE id = ?", params)

        effective_name = new_name if new_name is not None else entry["name"]
        for col, old_val, new_val in changes:
            _record_change(
                conn,
                project_id=proj,
                entry_id=entry["id"],
                entry_name=effective_name,
                action="update",
                target_type="entry",
                field=col,
                old_value=old_val,
                new_value=new_val,
                ts=ts,
            )

        conn.commit()
        return json.dumps({"success": True, "message": f"Entry '{effective_name}' updated"})
    finally:
        conn.close()


@mcp.tool()
def bible_add_attribute(
    name: str,
    key: str,
    value: str,
    project: str | None = None,
    status: str = "confirmed",
    chapter_number: int | None = None,
    chapter_context: str | None = None,
) -> str:
    """Add a structured key-value attribute to an entry, with optional chapter provenance.

    Args:
        name: Entry name
        key: Attribute key (e.g., "age", "appearance", "occupation", "speech_pattern")
        value: Attribute value
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
        status: confirmed, unverified, deprecated, or retconned (default "confirmed")
        chapter_number: Optional chapter number to auto-link a chapter_ref
        chapter_context: Optional context note for the linked chapter reference
    """
    err = _validate_status(status)
    if err:
        return json.dumps({"success": False, "message": err})

    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry = _resolve_entry(conn, name, proj)
        if not entry:
            return json.dumps(
                {"success": False, "message": f"No entry found for '{name}' in '{proj}'"}
            )

        ts = now_utc()
        cursor = conn.execute(
            """INSERT INTO attributes (entry_id, key, value, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (entry["id"], key, value, status, ts, ts),
        )
        attr_id = cursor.lastrowid

        if chapter_number is not None:
            conn.execute(
                """INSERT INTO chapter_refs
                   (entry_id, attribute_id, project_id, chapter_number, context, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (entry["id"], attr_id, proj, chapter_number, chapter_context, ts),
            )

        conn.execute("UPDATE entries SET updated_at = ? WHERE id = ?", (ts, entry["id"]))
        _record_change(
            conn,
            project_id=proj,
            entry_id=entry["id"],
            entry_name=entry["name"],
            action="add_attribute",
            target_type="attribute",
            field=key,
            old_value=None,
            new_value=value,
            ts=ts,
        )

        conn.commit()
        return json.dumps(
            {
                "success": True,
                "attribute_id": attr_id,
                "message": f"Attribute '{key}' added to '{entry['name']}'",
            }
        )
    finally:
        conn.close()


@mcp.tool()
def bible_update_attribute(
    name: str,
    key: str,
    value: str | None = None,
    status: str | None = None,
    project: str | None = None,
) -> str:
    """Update an existing attribute's value or verification status, logging the change.

    Args:
        name: Entry name
        key: Attribute key to update
        value: New value (omit to keep current)
        status: New status: confirmed, unverified, deprecated, or retconned
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
    """
    if status is not None:
        err = _validate_status(status)
        if err:
            return json.dumps({"success": False, "message": err})

    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry = _resolve_entry(conn, name, proj, include_deprecated=True)
        if not entry:
            return json.dumps(
                {"success": False, "message": f"No entry found for '{name}' in '{proj}'"}
            )

        attr = conn.execute(
            "SELECT * FROM attributes WHERE entry_id = ? AND key = ?",
            (entry["id"], key),
        ).fetchone()
        if not attr:
            return json.dumps(
                {
                    "success": False,
                    "message": f"No attribute '{key}' found on '{entry['name']}'",
                }
            )

        updates = []
        params: list = []
        changes: list[tuple[str, str | None, str | None]] = []

        if value is not None:
            updates.append("value = ?")
            params.append(value)
            changes.append((key, attr["value"], value))
        if status is not None:
            updates.append("status = ?")
            params.append(status)
            changes.append((f"{key}.status", attr["status"], status))

        if not updates:
            return json.dumps({"success": False, "message": "No fields to update"})

        ts = now_utc()
        updates.append("updated_at = ?")
        params.append(ts)
        params.append(attr["id"])

        conn.execute(f"UPDATE attributes SET {', '.join(updates)} WHERE id = ?", params)
        conn.execute("UPDATE entries SET updated_at = ? WHERE id = ?", (ts, entry["id"]))

        for field_name, old_val, new_val in changes:
            _record_change(
                conn,
                project_id=proj,
                entry_id=entry["id"],
                entry_name=entry["name"],
                action="update_attribute",
                target_type="attribute",
                field=field_name,
                old_value=old_val,
                new_value=new_val,
                ts=ts,
            )

        conn.commit()
        return json.dumps(
            {"success": True, "message": f"Attribute '{key}' on '{entry['name']}' updated"}
        )
    finally:
        conn.close()


@mcp.tool()
def bible_add_relationship(
    name_a: str,
    name_b: str,
    relationship_type: str,
    description: str | None = None,
    project: str | None = None,
) -> str:
    """Connect two entries with a typed relationship edge.

    Args:
        name_a: First entry name
        name_b: Second entry name
        relationship_type: Edge type (e.g., married_to, parent_of, created_by,
                           located_in, colleague_of, antagonist_of, triggers, resolves)
        description: Optional elaboration on the relationship
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
    """
    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry_a = _resolve_entry(conn, name_a, proj)
        entry_b = _resolve_entry(conn, name_b, proj)

        if not entry_a:
            return json.dumps(
                {"success": False, "message": f"No entry found for '{name_a}' in '{proj}'"}
            )
        if not entry_b:
            return json.dumps(
                {"success": False, "message": f"No entry found for '{name_b}' in '{proj}'"}
            )

        ts = now_utc()
        cursor = conn.execute(
            """INSERT INTO relationships
               (entry_id_a, entry_id_b, relationship_type, description, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (entry_a["id"], entry_b["id"], relationship_type, description, ts),
        )
        _record_change(
            conn,
            project_id=proj,
            entry_id=entry_a["id"],
            entry_name=entry_a["name"],
            action="add_relationship",
            target_type="relationship",
            field=relationship_type,
            old_value=None,
            new_value=entry_b["name"],
            ts=ts,
        )
        conn.commit()
        return json.dumps(
            {
                "success": True,
                "id": cursor.lastrowid,
                "message": f"Relationship: {entry_a['name']} —[{relationship_type}]→ {entry_b['name']}",
            }
        )
    finally:
        conn.close()


@mcp.tool()
def bible_add_chapter_ref(
    entry_name: str,
    chapter_number: int,
    context: str,
    project: str | None = None,
    attribute_key: str | None = None,
    chapter_title: str | None = None,
    page_or_section: str | None = None,
) -> str:
    """Link an entry or specific attribute to the chapter where it is established.

    Args:
        entry_name: Entry name to link
        chapter_number: Chapter number
        context: Brief factual note (e.g., "Vance discovers the altered telemetry log")
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
        attribute_key: Optional attribute key if citing a specific attribute
        chapter_title: Optional chapter title (e.g., "The Silent Orbit")
        page_or_section: Optional section marker (e.g., "opening scene", "epilogue")
    """
    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry = _resolve_entry(conn, entry_name, proj)
        if not entry:
            return json.dumps(
                {
                    "success": False,
                    "message": f"No entry found for '{entry_name}' in '{proj}'",
                }
            )

        attribute_id = None
        if attribute_key:
            attr = conn.execute(
                "SELECT id FROM attributes WHERE entry_id = ? AND key = ?",
                (entry["id"], attribute_key),
            ).fetchone()
            if not attr:
                return json.dumps(
                    {
                        "success": False,
                        "message": f"No attribute '{attribute_key}' found on '{entry['name']}'",
                    }
                )
            attribute_id = attr["id"]

        ts = now_utc()
        cursor = conn.execute(
            """INSERT INTO chapter_refs
               (entry_id, attribute_id, project_id, chapter_number, chapter_title, context, page_or_section, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry["id"],
                attribute_id,
                proj,
                chapter_number,
                chapter_title,
                context,
                page_or_section,
                ts,
            ),
        )
        conn.commit()
        return json.dumps(
            {
                "success": True,
                "id": cursor.lastrowid,
                "message": f"Chapter {chapter_number} ref added to '{entry['name']}'",
            }
        )
    finally:
        conn.close()


@mcp.tool()
def bible_add_tag(
    entry_name: str,
    tag: str,
    project: str | None = None,
) -> str:
    """Attach a tag to an entry (idempotent if the tag is already attached).

    Args:
        entry_name: Entry name
        tag: Tag string (e.g., "act_2", "signal_mystery", "pov_character")
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
    """
    proj = _resolve_project(project)
    clean_tag = tag.strip()
    if not clean_tag:
        return json.dumps({"success": False, "message": "Tag cannot be empty"})

    conn = get_db()
    try:
        entry = _resolve_entry(conn, entry_name, proj)
        if not entry:
            return json.dumps(
                {
                    "success": False,
                    "message": f"No entry found for '{entry_name}' in '{proj}'",
                }
            )

        conn.execute(
            "INSERT OR IGNORE INTO tags (entry_id, tag) VALUES (?, ?)",
            (entry["id"], clean_tag),
        )
        conn.commit()
        return json.dumps(
            {"success": True, "message": f"Tag '{clean_tag}' added to '{entry['name']}'"}
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Utility & Verification Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def bible_stats(project: str | None = None) -> str:
    """Get an overview of the database: project counts, category breakdown, and unverified items.

    Args:
        project: Optional project ID to scope stats (omit for all projects)
    """
    conn = get_db()
    try:
        if project:
            projects = _rows_to_list(
                conn.execute(
                    "SELECT * FROM projects WHERE id = ? ORDER BY id", (project,)
                ).fetchall()
            )
        else:
            projects = _rows_to_list(
                conn.execute("SELECT * FROM projects ORDER BY id").fetchall()
            )

        stats = []
        for proj in projects:
            pid = proj["id"]
            cats = _rows_to_list(
                conn.execute(
                    """SELECT category, COUNT(*) AS count
                       FROM entries WHERE project_id = ?
                       GROUP BY category ORDER BY category""",
                    (pid,),
                ).fetchall()
            )
            total = sum(c["count"] for c in cats)
            status_rows = conn.execute(
                """SELECT status, COUNT(*) AS count
                   FROM entries WHERE project_id = ?
                   GROUP BY status""",
                (pid,),
            ).fetchall()
            status_counts = {r["status"]: r["count"] for r in status_rows}
            attr_count = conn.execute(
                """SELECT COUNT(*) AS count FROM attributes a
                   JOIN entries e ON e.id = a.entry_id
                   WHERE e.project_id = ?""",
                (pid,),
            ).fetchone()["count"]
            rel_count = conn.execute(
                """SELECT COUNT(*) AS count FROM relationships r
                   JOIN entries e ON e.id = r.entry_id_a
                   WHERE e.project_id = ?""",
                (pid,),
            ).fetchone()["count"]
            ref_count = conn.execute(
                "SELECT COUNT(*) AS count FROM chapter_refs WHERE project_id = ?",
                (pid,),
            ).fetchone()["count"]

            stats.append(
                {
                    "project": pid,
                    "title": proj["title"],
                    "description": proj["description"],
                    "total_entries": total,
                    "confirmed": status_counts.get("confirmed", 0),
                    "unverified": status_counts.get("unverified", 0),
                    "deprecated": status_counts.get("deprecated", 0),
                    "retconned": status_counts.get("retconned", 0),
                    "attributes": attr_count,
                    "relationships": rel_count,
                    "chapter_refs": ref_count,
                    "categories": cats,
                }
            )

        return json.dumps({"projects": stats}, indent=2)
    finally:
        conn.close()


@mcp.tool()
def bible_verify(
    entry_name: str,
    status: str,
    attribute_key: str | None = None,
    project: str | None = None,
) -> str:
    """Set the verification status of an entry or attribute (confirmed, unverified, deprecated, retconned).

    Args:
        entry_name: Entry name
        status: Target status: confirmed, unverified, deprecated, or retconned
        attribute_key: Optional attribute key (omit to update the entry itself)
        project: Project ID (defaults to BOOK_BIBLE_DEFAULT_PROJECT or "default")
    """
    err = _validate_status(status)
    if err:
        return json.dumps({"success": False, "message": err})

    proj = _resolve_project(project)
    conn = get_db()
    try:
        entry = _resolve_entry(conn, entry_name, proj, include_deprecated=True)
        if not entry:
            return json.dumps(
                {
                    "success": False,
                    "message": f"No entry found for '{entry_name}' in '{proj}'",
                }
            )

        ts = now_utc()
        if attribute_key:
            attr = conn.execute(
                "SELECT id, status FROM attributes WHERE entry_id = ? AND key = ?",
                (entry["id"], attribute_key),
            ).fetchone()
            if not attr:
                return json.dumps(
                    {
                        "success": False,
                        "message": f"No attribute '{attribute_key}' found on '{entry['name']}'",
                    }
                )
            conn.execute(
                "UPDATE attributes SET status = ?, updated_at = ? WHERE id = ?",
                (status, ts, attr["id"]),
            )
            conn.execute(
                "UPDATE entries SET updated_at = ? WHERE id = ?", (ts, entry["id"])
            )
            _record_change(
                conn,
                project_id=proj,
                entry_id=entry["id"],
                entry_name=entry["name"],
                action="verify",
                target_type="attribute",
                field=f"{attribute_key}.status",
                old_value=attr["status"],
                new_value=status,
                ts=ts,
            )
            target = f"attribute '{attribute_key}' on '{entry['name']}'"
        else:
            conn.execute(
                "UPDATE entries SET status = ?, updated_at = ? WHERE id = ?",
                (status, ts, entry["id"]),
            )
            _record_change(
                conn,
                project_id=proj,
                entry_id=entry["id"],
                entry_name=entry["name"],
                action="verify",
                target_type="entry",
                field="status",
                old_value=entry["status"],
                new_value=status,
                ts=ts,
            )
            target = f"entry '{entry['name']}'"

        conn.commit()
        return json.dumps({"success": True, "message": f"{target} marked as {status}"})
    finally:
        conn.close()


@mcp.tool()
def bible_history(
    days: int = 7,
    project: str | None = None,
    entry_name: str | None = None,
) -> str:
    """Show recently modified entries and the field-level change audit log.

    Args:
        days: Look back this many days (default 7)
        project: Optional project ID filter
        entry_name: Optional entry name filter (narrows results to one entry)
    """
    conn = get_db()
    try:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

        entry_sql = "SELECT * FROM entries WHERE (created_at >= ? OR updated_at >= ?)"
        entry_params: list = [cutoff, cutoff]
        if project:
            entry_sql += " AND project_id = ?"
            entry_params.append(project)
        if entry_name:
            entry_sql += " AND LOWER(name) = LOWER(?)"
            entry_params.append(entry_name)
        entry_sql += " ORDER BY updated_at DESC, id DESC"

        entry_rows = conn.execute(entry_sql, entry_params).fetchall()
        entries = []
        for row in entry_rows:
            d = _row_to_dict(row)
            d["tags"] = _get_tags(conn, row["id"])
            entries.append(d)

        log_sql = "SELECT * FROM change_log WHERE created_at >= ?"
        log_params: list = [cutoff]
        if project:
            log_sql += " AND project_id = ?"
            log_params.append(project)
        if entry_name:
            log_sql += " AND LOWER(entry_name) = LOWER(?)"
            log_params.append(entry_name)
        log_sql += " ORDER BY id DESC"

        changes = _rows_to_list(conn.execute(log_sql, log_params).fetchall())

        return json.dumps(
            {
                "count": len(entries),
                "entries": entries,
                "change_count": len(changes),
                "changes": changes,
            },
            indent=2,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="book-bible-server",
        description="Book Bible MCP Server — structured continuity database for creative works.",
    )
    parser.add_argument(
        "--db",
        metavar="PATH",
        default=None,
        help=(
            "Path to the SQLite database file "
            "(overrides BOOK_BIBLE_DB; default: ~/.local/share/book-bible/bible.db)"
        ),
    )
    parser.add_argument(
        "--project",
        metavar="PROJECT_ID",
        default=None,
        help=(
            "Default project ID when tool calls omit project "
            '(overrides BOOK_BIBLE_DEFAULT_PROJECT; default: "default")'
        ),
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Create or verify the database schema and exit without starting the MCP server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.db:
        set_db_path(args.db)
    if args.project:
        set_default_project(args.project)

    resolved_path = init_db()
    if args.init_only:
        print(f"Database initialized at: {resolved_path}")
        return

    mcp.run()


if __name__ == "__main__":
    main()
