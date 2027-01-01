"""Core episodic/semantic memory CRUD, FTS5 search, supersession, retirement, rewrite, and dedupe."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime, timezone

from smart_memory import db, embedder as emb_mod, links

CORRECTION_HINT = (
    "Outdated? Save a new memory naming #<old>, then call "
    "memory_supersede(stale_id=<old>, superseded_by=<new>, actor=<you>, reason=<why>). "
    "Never overwrite the old row in place."
)

EXCERPT_CHARS = 280
OPEN_REINFORCEMENT = 0.25
OPEN_CREDIT_MAX_IDS = 5

_FTS_TERM = re.compile(r"[^\W_]+(?:[-_.'][^\W_]+)*")
_FTS_MAX_TERMS = 32
_FTS_STOPWORDS = frozenset(
    "a an and are as at be but by can do does did for from had has have how i if in into "
    "is it its me my of on or our should so that the their then there these this to was "
    "we were what when where which who why will with would you your".split()
)


def _check_importance(value) -> tuple[int | None, str | None]:
    if isinstance(value, bool):
        return None, "importance must be an integer 1..5 (got bool)"
    if isinstance(value, float):
        if value.is_integer() and 1 <= int(value) <= 5:
            return int(value), None
        return None, f"importance must be an integer 1..5 (got {value})"
    if isinstance(value, int) and 1 <= value <= 5:
        return value, None
    return None, f"importance must be an integer 1..5 (got {value!r})"


def _validate_session_date(session_date: str | None) -> tuple[str | None, str | None]:
    if session_date is None or (isinstance(session_date, str) and not session_date.strip()):
        return datetime.now(timezone.utc).strftime("%Y-%m-%d"), None
    sd = session_date.strip() if isinstance(session_date, str) else ""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", sd):
        return None, f"session_date must be YYYY-MM-DD (got {session_date!r})"
    try:
        datetime.strptime(sd, "%Y-%m-%d")
    except ValueError:
        return None, f"session_date is not a valid calendar date: {session_date!r}"
    return sd, None


def _names_target(conn: sqlite3.Connection, successor_id: int, stale_id: int) -> bool:
    """True when `successor_id`'s title or content explicitly cites `#<stale_id>`."""
    row = conn.execute(
        "SELECT title, content FROM memories WHERE id = ?", (successor_id,)
    ).fetchone()
    if row is None:
        return False
    text = f"{row['title'] or ''}\n{row['content'] or ''}"
    return re.search(rf"(?<!\d)#{int(stale_id)}(?!\d)", text) is not None


def check_these(
    conn: sqlite3.Connection,
    new_id: int,
    author: str,
    caller_namespace: str | None = None,
    k: int = 3,
) -> list[dict]:
    """Return up to `k` nearest existing non-superseded, non-credential memories for contradiction review."""
    me = conn.execute(
        "SELECT embedding, model_id FROM memory_embeddings WHERE entry_id = ?", (new_id,)
    ).fetchone()
    if me is None:
        return []
    qvec = emb_mod.decode_blob(me["embedding"])
    expected_bytes = emb_mod.vec_dim(qvec) * 4
    first_author = next((p for p in db.author_tokens(author)), None)
    vs, vp = db.visible_clause("m", first_author, caller_namespace)
    rows = conn.execute(
        "SELECT m.id, m.title, m.author, m.created_at, e.embedding, m.tags, m.content "
        "FROM memories m JOIN memory_embeddings e ON e.entry_id = m.id "
        f"WHERE m.id != ? AND m.superseded_by IS NULL AND e.model_id = ?{vs}{db.held_clause('m')}",
        [new_id, me["model_id"]] + vp,
    ).fetchall()
    if not rows:
        return []
    valid_rows = []
    vecs = []
    for r in rows:
        blob = r["embedding"]
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != expected_bytes:
            continue
        valid_rows.append(r)
        vecs.append(emb_mod.decode_blob(blob))
    if not valid_rows:
        return []
    sims = emb_mod.batch_dots(vecs, qvec)
    order = sorted(range(len(valid_rows)), key=lambda i: -sims[i])
    out: list[dict] = []
    for i in order:
        r = valid_rows[i]
        if emb_mod.is_credential_row(r["tags"] or "", r["content"] or ""):
            continue
        out.append(
            {
                "id": int(r["id"]),
                "title": r["title"],
                "author": r["author"],
                "created_at": r["created_at"],
                "sim": round(float(sims[i]), 4),
            }
        )
        if len(out) >= k:
            break
    return out


def memory_save(
    conn: sqlite3.Connection,
    title: str,
    content: str,
    author: str,
    namespace: str = "default",
    tags: str | None = None,
    importance: int = 3,
    session_date: str | None = None,
    unresolved: str | None = None,
    untrusted_ctx: str | None = None,
    breadcrumb: bool = False,
    visibility: str = "namespace",
    mem_type: str = "episodic",
    session_id: str | None = None,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Save a new memory, embed it if indexable, suggest nearest neighbors, and enqueue link candidates."""
    if not (title or "").strip() or not (content or "").strip():
        return {"success": False, "error": "missing_content", "message": "title and content are required."}
    norm_author = db.canonical_authors(author)
    if not norm_author:
        return {"success": False, "error": "missing_author", "message": "author is required."}
    norm_ns = db.norm_id(namespace)
    if not norm_ns:
        return {"success": False, "error": "missing_namespace", "message": "namespace cannot be blank."}
    imp, imp_err = _check_importance(importance)
    if imp_err:
        return {"success": False, "error": "bad_importance", "message": imp_err}
    sd, sd_err = _validate_session_date(session_date)
    if sd_err:
        return {"success": False, "error": "bad_session_date", "message": sd_err}
    vis = db.norm_id(visibility) or "namespace"
    if vis not in db.VALID_VISIBILITIES:
        return {
            "success": False,
            "error": "bad_visibility",
            "message": f"visibility must be one of {db.VALID_VISIBILITIES} (got {visibility!r})",
        }
    mt = db.norm_id(mem_type) or "episodic"
    if mt not in db.VALID_MEM_TYPES:
        return {
            "success": False,
            "error": "bad_mem_type",
            "message": f"mem_type must be one of {db.VALID_MEM_TYPES} (got {mem_type!r})",
        }

    decay_rate = 14.0 if breadcrumb else None
    cur = conn.execute(
        "INSERT INTO memories (namespace, author, title, content, tags, mem_type, importance, "
        "session_date, visibility, unresolved, untrusted_ctx, decay_rate, session_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            norm_ns,
            norm_author,
            title.strip(),
            content.strip(),
            tags.strip() if isinstance(tags, str) and tags.strip() else None,
            mt,
            imp,
            sd,
            vis,
            unresolved.strip() if isinstance(unresolved, str) and unresolved.strip() else None,
            untrusted_ctx.strip() if isinstance(untrusted_ctx, str) and untrusted_ctx.strip() else None,
            decay_rate,
            session_id.strip() if isinstance(session_id, str) and session_id.strip() else None,
        ),
    )
    mid = int(cur.lastrowid)
    conn.commit()

    ok, cause = emb_mod.embed_and_store(
        conn, mid, title.strip(), content.strip(), tags, embedder=embedder, strict=True
    )
    out: dict = {
        "success": True,
        "id": mid,
        "namespace": norm_ns,
        "author": norm_author,
        "visibility": vis,
        "mem_type": mt,
        "session_date": sd,
        "embedded": bool(ok),
    }
    if not ok:
        if cause:
            out["embed_error"] = cause
        else:
            out["embed_declined"] = (
                "Row saved to SQLite and reachable by ID or tag query, but declined from "
                "associative embedding (credential guard or <5 alphanumeric characters)."
            )
    else:
        near = check_these(conn, mid, norm_author, caller_namespace=norm_ns)
        if near:
            out["check_these"] = near
        q_info = links.enqueue_candidates(
            conn, mid, norm_author, [n["id"] for n in near], caller_namespace=norm_ns
        )
        if q_info:
            out["link_queue"] = q_info
    return out


# ---------- Read helpers ----------


def _format_row(row: sqlite3.Row, full: bool = False) -> dict:
    d = dict(row)
    content = d.get("content") or ""
    d["content_chars"] = len(content)
    if not full and len(content) > EXCERPT_CHARS:
        d["snippet"] = content[:EXCERPT_CHARS] + f"… [truncated, {len(content)} chars total]"
        d.pop("content", None)
    for k in ("duplicate_of", "duplicate_marked_at", "duplicate_marked_by"):
        if d.get(k) is None:
            d.pop(k, None)
    for k in ("retired_at", "retired_by", "retired_reason"):
        if d.get(k) is None:
            d.pop(k, None)
    if d.get("untrusted_ctx") is None:
        d.pop("untrusted_ctx", None)
    if d.get("unresolved") is None:
        d.pop("unresolved", None)
    if d.get("session_id") is None:
        d.pop("session_id", None)
    return d


def _attach_folded_duplicates(
    conn: sqlite3.Connection,
    rows: list[dict],
    caller: str | None,
    caller_namespace: str | None,
    include_private: bool,
) -> None:
    ids = [int(d["id"]) for d in rows if d.get("id") is not None]
    if not ids:
        return
    vs, vp = db.visible_clause("", caller, caller_namespace, include_private=include_private)
    got: dict[int, list[int]] = {}
    for start in range(0, len(ids), 500):
        part = ids[start : start + 500]
        for cid, held in conn.execute(
            f"SELECT id, duplicate_of FROM memories WHERE duplicate_of IN ({','.join('?' * len(part))})"
            + vs
            + db.live_clause("")
            + " ORDER BY id",
            part + vp,
        ).fetchall():
            got.setdefault(held, []).append(cid)
    for d in rows:
        if got.get(d["id"]):
            d["folded_duplicates"] = got[d["id"]]


def _attach_supersession_metadata(conn: sqlite3.Connection, rows: list[dict]) -> int:
    count = 0
    for d in rows:
        if d.get("superseded_by") is not None:
            chain = db.walk_supersession(conn, int(d["id"]))
            if chain:
                count += 1
                d["SUPERSEDED"] = True
                d["corrected_by"] = chain
                d["current_truth_id"] = chain[-1]["id"]
        elif d.get("proposed_superseded_by") is not None:
            d["PROPOSED_CORRECTION"] = d["proposed_superseded_by"]
    return count


def _credit_opened(conn: sqlite3.Connection, ids: list[int]) -> None:
    clean = sorted({int(i) for i in ids})
    if not clean or len(clean) > OPEN_CREDIT_MAX_IDS:
        return
    try:
        conn.execute(
            "UPDATE memories SET reinforcement = COALESCE(reinforcement, 0.0) + ?, "
            "last_reinforced_at = datetime('now') "
            "WHERE superseded_by IS NULL AND proposed_superseded_by IS NULL "
            "AND decay_rate IS NULL AND retired_at IS NULL "
            "AND (last_reinforced_at IS NULL OR date(last_reinforced_at) < date('now')) "
            f"AND id IN ({','.join('?' * len(clean))})",
            (OPEN_REINFORCEMENT, *clean),
        )
        conn.commit()
    except sqlite3.Error:
        pass


def _fts_deliberate(search: str) -> bool:
    words = search.split()
    return (
        '"' in search
        or "NEAR(" in search
        or "AND" in words
        or "OR" in words
        or ("NOT" in words and len(words) <= 3)
    )


def _fts_terms(search: str) -> list[str]:
    words = _FTS_TERM.findall(search)[:_FTS_MAX_TERMS]
    kept = [w for w in words if w.lower() not in _FTS_STOPWORDS]
    chosen = kept if len(kept) >= 2 else words
    return ['"' + w.replace('"', '""') + '"' for w in chosen]


def memory_query(
    conn: sqlite3.Connection,
    search: str | None = None,
    ids: str | list[int] | None = None,
    namespace: str | None = None,
    author: str | None = None,
    tags: str | None = None,
    mem_type: str | None = None,
    min_importance: int | None = None,
    limit: int = 20,
    full: bool = False,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
    include_retired: bool = False,
    history: bool = False,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Query memories by direct IDs, FTS5 full-text search, or structured filters.

    Direct `ids` lookup bypasses the courtesy visibility filter (opening any row
    transparently, including superseded or retired rows, with full chains).
    """
    # Direct ID lookup
    if ids is not None:
        id_list: list[int] = []
        if isinstance(ids, (list, tuple)):
            raw_parts = list(ids)
        else:
            raw_parts = [p.strip() for p in str(ids).split(",") if p.strip()]
        for part in raw_parts:
            try:
                id_list.append(db.parse_id(part))
            except (TypeError, ValueError):
                return {"success": False, "error": "bad_id", "message": f"Invalid memory id: {part!r}"}
        if not id_list:
            return {"count": 0, "memories": []}
        rows = conn.execute(
            f"SELECT * FROM memories WHERE id IN ({','.join('?' * len(id_list))}) ORDER BY id ASC",
            id_list,
        ).fetchall()
        out_rows = [_format_row(r, full=True) for r in rows]
        _attach_supersession_metadata(conn, out_rows)
        _attach_folded_duplicates(conn, out_rows, caller, caller_namespace, include_private=True)
        links.attach_links(
            conn,
            out_rows,
            caller=caller,
            caller_namespace=caller_namespace,
            current_only=False,
            include_private=True,
            embedder=embedder,
        )
        if history:
            for d in out_rows:
                h_rows = conn.execute(
                    "SELECT id, kind, title, content, mem_type, actor, reason, at "
                    "FROM memory_history WHERE memory_id = ? ORDER BY id DESC",
                    (d["id"],),
                ).fetchall()
                d["history"] = [dict(hr) for hr in h_rows]
        _credit_opened(conn, [d["id"] for d in out_rows])
        payload: dict = {"count": len(out_rows), "memories": out_rows}
        if out_rows:
            payload["correct"] = CORRECTION_HINT
        return payload

    # Structured filter clauses
    where = ["1=1"]
    params: list = []
    if namespace and db.norm_id(namespace) != "all":
        where.append("LOWER(m.namespace) = ?")
        params.append(db.norm_id(namespace))
    if author:
        au = db.norm_id(author)
        where.append("(',' || LOWER(REPLACE(COALESCE(m.author,''), ' ', '')) || ',') LIKE ?")
        params.append(f"%,{au},%")
    if tags:
        for t in [x.strip().lower() for x in tags.split(",") if x.strip()]:
            where.append("LOWER(COALESCE(m.tags, '')) LIKE ?")
            params.append(f"%{t}%")
    if mem_type:
        where.append("LOWER(m.mem_type) = ?")
        params.append(db.norm_id(mem_type))
    if min_importance is not None:
        where.append("m.importance >= ?")
        params.append(int(min_importance))

    vs, vp = db.visible_clause("m", caller, caller_namespace, include_private=include_private)
    params.extend(vp)
    extra_clauses = vs
    if not include_retired:
        extra_clauses += db.live_clause("m")
    if search and search.strip():
        extra_clauses += " AND m.duplicate_of IS NULL"
    if not include_superseded:
        extra_clauses += " AND m.superseded_by IS NULL"

    lim = max(1, min(int(limit), 200))
    partial_fallback = False

    if search and search.strip():
        s = search.strip()
        base_sql = (
            "SELECT m.* FROM memories m "
            "JOIN memories_fts f ON f.rowid = m.id "
            f"WHERE memories_fts MATCH ? AND {' AND '.join(where)}{extra_clauses} "
            "ORDER BY f.rank LIMIT ?"
        )
        rows = []
        if _fts_deliberate(s):
            try:
                rows = conn.execute(base_sql, [s] + params + [lim]).fetchall()
            except sqlite3.OperationalError:
                terms = _fts_terms(s)
                if terms:
                    rows = conn.execute(base_sql, [" ".join(terms)] + params + [lim]).fetchall()
        else:
            terms = _fts_terms(s)
            if terms:
                rows = conn.execute(base_sql, [" ".join(terms)] + params + [lim]).fetchall()
                if not rows and len(terms) > 1:
                    rows = conn.execute(base_sql, [" OR ".join(terms)] + params + [lim]).fetchall()
                    partial_fallback = bool(rows)
    else:
        rows = conn.execute(
            f"SELECT m.* FROM memories m WHERE {' AND '.join(where)}{extra_clauses} "
            "ORDER BY m.id DESC LIMIT ?",
            params + [lim],
        ).fetchall()

    out_rows = [_format_row(r, full=full) for r in rows]
    _attach_supersession_metadata(conn, out_rows)
    _attach_folded_duplicates(conn, out_rows, caller, caller_namespace, include_private)
    links.attach_links(
        conn,
        out_rows,
        caller=caller,
        caller_namespace=caller_namespace,
        current_only=not include_superseded,
        include_private=include_private,
        query=search if search and search.strip() else None,
        embedder=embedder,
    )
    payload = {"count": len(out_rows), "memories": out_rows}
    if partial_fallback:
        payload["partial_match"] = True
    if out_rows:
        payload["correct"] = CORRECTION_HINT
    return payload


def memory_recent(
    conn: sqlite3.Connection,
    n: int = 5,
    namespace: str | None = None,
    full: bool = False,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
) -> dict:
    """Return the `n` most recent non-retired memories visible to caller."""
    return memory_query(
        conn,
        namespace=namespace,
        limit=max(1, min(int(n), 100)),
        full=full,
        caller=caller,
        caller_namespace=caller_namespace,
        include_private=include_private,
        include_superseded=include_superseded,
    )


# ---------- Non-destructive supersession ----------


def memory_supersede(
    conn: sqlite3.Connection,
    stale_id: int,
    superseded_by: int,
    actor: str,
    reason: str,
    machine: bool = False,
) -> dict:
    """Mark `stale_id` superseded by `superseded_by` without deleting or rewriting history."""
    who = db.norm_id(actor)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {
            "ok": False,
            "error": "missing_reason",
            "message": "A non-empty reason is required to supersede a memory.",
        }
    try:
        sid = db.parse_id(stale_id)
        nid = db.parse_id(superseded_by)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": "bad_id", "message": str(exc)}
    if sid == nid:
        return {"ok": False, "error": "self_supersede", "message": "A memory cannot supersede itself."}

    rows = {
        r["id"]: r
        for r in conn.execute(
            "SELECT id, created_at, superseded_by, retired_at, "
            "COALESCE(date(session_date), date(created_at)) AS mdate "
            "FROM memories WHERE id IN (?, ?)",
            (sid, nid),
        ).fetchall()
    }
    if sid not in rows:
        return {"ok": False, "error": "not_found", "message": f"Memory {sid} not found."}
    if nid not in rows:
        return {"ok": False, "error": "not_found", "message": f"Memory {nid} not found."}

    old, new = rows[sid], rows[nid]
    if old["retired_at"] is not None:
        return {
            "ok": False,
            "error": "retired",
            "message": f"Memory {sid} is retired; unretire it before superseding.",
        }

    # Cycle detection
    seen = {sid}
    cur = nid
    while cur is not None:
        if cur in seen:
            return {"ok": False, "error": "cycle", "message": "Supersession would create a cycle."}
        seen.add(cur)
        nxt = conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (cur,)).fetchone()
        cur = nxt[0] if nxt else None

    names_target = bool(machine) and _names_target(conn, nid, sid)
    direct = (not machine) or names_target

    if direct and new["retired_at"] is not None:
        return {
            "ok": False,
            "error": "retired_successor",
            "message": f"Memory {nid} is retired and cannot be a direct supersession successor.",
        }

    warning = None
    if (new["mdate"] or "", new["created_at"] or "") < (old["mdate"] or "", old["created_at"] or ""):
        warning = (
            f"Successor #{nid} ({new['mdate']}) predates stale memory #{sid} ({old['mdate']}) "
            "— marked anyway; verify argument order."
        )

    col = "superseded_by" if direct else "proposed_superseded_by"
    prev = old["superseded_by"]
    clean_reason = reason.strip()

    if direct and prev is not None and prev != nid:
        conn.execute(
            "INSERT INTO memory_supersessions (stale_id, superseded_by, actor, reason, machine, action) "
            "VALUES (?, ?, ?, ?, ?, 'unmark')",
            (sid, prev, who, f"replaced by #{nid}: {clean_reason}", int(bool(machine))),
        )
    conn.execute(f"UPDATE memories SET {col} = ? WHERE id = ?", (nid, sid))
    conn.execute(
        "INSERT INTO memory_supersessions (stale_id, superseded_by, actor, reason, machine, action) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (sid, nid, who, clean_reason, int(bool(machine)), "mark" if direct else "propose"),
    )
    if direct:
        # Unfold any duplicate fold involving the successor or stale row
        conn.execute(
            "UPDATE memories SET duplicate_of = NULL, duplicate_marked_at = NULL, duplicate_marked_by = NULL "
            "WHERE id IN (?, ?) AND duplicate_of IS NOT NULL",
            (sid, nid),
        )
        for mid in (sid, nid):
            conn.execute(
                "UPDATE memories SET reinforcement = COALESCE(reinforcement, 0.0) + 1.0, "
                "last_reinforced_at = datetime('now') WHERE id = ?",
                (mid,),
            )
    conn.commit()

    out: dict = {
        "ok": True,
        "id": sid,
        col: nid,
        "by": who,
        "reason": clean_reason,
        "earned_direct_write": bool(names_target),
    }
    if warning:
        out["warning"] = warning
    return out


def memory_unsupersede(
    conn: sqlite3.Connection,
    memory_id: int,
    actor: str,
    reason: str,
) -> dict:
    """Clear `superseded_by` (and any pending `proposed_superseded_by`) and log the unmark."""
    who = db.norm_id(actor)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"ok": False, "error": "missing_reason", "message": "reason is required."}
    try:
        mid = db.parse_id(memory_id)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": "bad_id", "message": str(exc)}
    row = conn.execute(
        "SELECT superseded_by, proposed_superseded_by FROM memories WHERE id = ?", (mid,)
    ).fetchone()
    if row is None:
        return {"ok": False, "error": "not_found", "message": f"Memory {mid} not found."}
    prev = row["superseded_by"] if row["superseded_by"] is not None else row["proposed_superseded_by"]
    if prev is None:
        return {
            "ok": False,
            "error": "not_superseded",
            "message": f"Memory {mid} is neither superseded nor carrying a proposed correction.",
        }
    conn.execute(
        "UPDATE memories SET superseded_by = NULL, proposed_superseded_by = NULL WHERE id = ?",
        (mid,),
    )
    conn.execute(
        "INSERT INTO memory_supersessions (stale_id, superseded_by, actor, reason, machine, action) "
        "VALUES (?, ?, ?, ?, 0, 'unmark')",
        (mid, prev, who, reason.strip()),
    )
    conn.commit()
    return {
        "ok": True,
        "id": mid,
        "was_superseded_by": prev,
        "by": who,
        "reason": reason.strip(),
    }


# ---------- Retire / unretire, rewrite / restore, resolve, visibility, fold ----------


def memory_retire(
    conn: sqlite3.Connection,
    memory_id: int,
    actor: str,
    reason: str,
    force: bool = False,
) -> dict:
    """De-index a memory without deleting its row, links, vectors, or history."""
    who = db.norm_id(actor)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"ok": False, "error": "missing_reason", "message": "reason is required."}
    row = conn.execute(
        "SELECT id, retired_at FROM memories WHERE id = ?", (int(memory_id),)
    ).fetchone()
    if row is None:
        return {"ok": False, "error": "not_found", "message": f"Memory {memory_id} not found."}
    if row["retired_at"] is not None:
        return {"ok": False, "error": "already_retired", "message": f"Memory {memory_id} is already retired."}
    if not force:
        deps = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM memories WHERE superseded_by = ? AND retired_at IS NULL ORDER BY id",
                (int(memory_id),),
            ).fetchall()
        ]
        if deps:
            return {
                "ok": False,
                "error": "live_supersede_target",
                "message": (
                    f"Memory {memory_id} is the live supersession target of {deps}; "
                    "pass force=True to retire it anyway."
                ),
            }
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    clean_reason = reason.strip()
    released = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM memories WHERE duplicate_of = ? ORDER BY id", (int(memory_id),)
        ).fetchall()
    ]
    for cid in released:
        conn.execute(
            "UPDATE memories SET duplicate_of = NULL, duplicate_marked_at = NULL, duplicate_marked_by = NULL "
            "WHERE id = ?",
            (cid,),
        )
        conn.execute(
            "INSERT INTO dedupe_log (new_id, held_id, action, actor, reason) VALUES (?, ?, 'unfold', 'retire-release', ?)",
            (cid, int(memory_id), clean_reason),
        )
    conn.execute(
        "UPDATE memories SET retired_at = ?, retired_by = ?, retired_reason = ? WHERE id = ?",
        (now, who, clean_reason, int(memory_id)),
    )
    conn.execute(
        "INSERT INTO memory_history (memory_id, actor, reason, kind) VALUES (?, ?, ?, 'retire')",
        (int(memory_id), who, clean_reason),
    )
    conn.commit()
    out: dict = {
        "ok": True,
        "id": int(memory_id),
        "retired_at": now,
        "by": who,
        "reason": clean_reason,
    }
    if released:
        out["released_duplicates"] = released
    return out


def memory_unretire(
    conn: sqlite3.Connection,
    memory_id: int,
    actor: str,
    reason: str,
) -> dict:
    """Restore a retired memory byte-for-byte back onto every search surface."""
    who = db.norm_id(actor)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"ok": False, "error": "missing_reason", "message": "reason is required."}
    row = conn.execute(
        "SELECT id, retired_at FROM memories WHERE id = ?", (int(memory_id),)
    ).fetchone()
    if row is None:
        return {"ok": False, "error": "not_found", "message": f"Memory {memory_id} not found."}
    if row["retired_at"] is None:
        return {"ok": False, "error": "not_retired", "message": f"Memory {memory_id} is not retired."}
    conn.execute(
        "UPDATE memories SET retired_at = NULL, retired_by = NULL, retired_reason = NULL WHERE id = ?",
        (int(memory_id),),
    )
    conn.execute(
        "INSERT INTO memory_history (memory_id, actor, reason, kind) VALUES (?, ?, ?, 'unretire')",
        (int(memory_id), who, reason.strip()),
    )
    conn.commit()
    return {"ok": True, "id": int(memory_id), "by": who, "reason": reason.strip()}


def memory_rewrite(
    conn: sqlite3.Connection,
    memory_id: int,
    title: str,
    content: str,
    mem_type: str,
    actor: str,
    reason: str,
    force: bool = False,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Rewrite a memory in place while archiving the previous version in `memory_history`."""
    who = db.norm_id(actor)
    mt = db.norm_id(mem_type)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"ok": False, "error": "missing_reason", "message": "reason is required."}
    if not (title or "").strip() or not (content or "").strip():
        return {"ok": False, "error": "missing_content", "message": "title and content are required."}
    if mt not in db.VALID_MEM_TYPES:
        return {"ok": False, "error": "bad_mem_type", "message": f"mem_type must be one of {db.VALID_MEM_TYPES}"}
    row = conn.execute(
        "SELECT id, title, content, mem_type, tags FROM memories WHERE id = ?", (int(memory_id),)
    ).fetchone()
    if row is None:
        return {"ok": False, "error": "not_found", "message": f"Memory {memory_id} not found."}
    if not force:
        deps = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM memories WHERE superseded_by = ? AND retired_at IS NULL ORDER BY id",
                (int(memory_id),),
            ).fetchall()
        ]
        if deps:
            return {
                "ok": False,
                "error": "live_supersede_target",
                "message": (
                    f"Memory {memory_id} is a live supersede target of {deps}; "
                    "save a new correction and supersede instead, or pass force=True."
                ),
            }
    if (row["title"], row["content"], row["mem_type"]) == (title, content, mt):
        return {"ok": False, "error": "no_change", "message": "New title, content, and mem_type match existing row."}
    cur = conn.execute(
        "INSERT INTO memory_history (memory_id, title, content, mem_type, actor, reason, kind) "
        "VALUES (?, ?, ?, ?, ?, ?, 'rewrite')",
        (int(memory_id), row["title"], row["content"], row["mem_type"], who, reason.strip()),
    )
    hid = int(cur.lastrowid)
    conn.execute(
        "UPDATE memories SET title = ?, content = ?, mem_type = ? WHERE id = ?",
        (title, content, mt, int(memory_id)),
    )
    conn.commit()
    emb_mod.delete_embedding(conn, int(memory_id))
    ok, cause = emb_mod.embed_and_store(
        conn, int(memory_id), title, content, row["tags"], embedder=embedder, strict=True
    )
    out: dict = {
        "ok": True,
        "id": int(memory_id),
        "history_id": hid,
        "by": who,
        "reason": reason.strip(),
        "embedded": bool(ok),
    }
    if not ok and cause:
        out["embed_error"] = cause
    return out


def memory_restore(
    conn: sqlite3.Connection,
    memory_id: int,
    history_id: int,
    actor: str,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Restore an archived version from `memory_history` (or unresolve a cleared `unresolved` line)."""
    h = conn.execute(
        "SELECT id, memory_id, kind, title, content, mem_type FROM memory_history WHERE id = ?",
        (int(history_id),),
    ).fetchone()
    if h is None or int(h["memory_id"]) != int(memory_id):
        return {
            "ok": False,
            "error": "not_found",
            "message": f"History entry #{history_id} does not belong to memory #{memory_id}.",
        }
    if h["kind"] == "resolve":
        who = db.norm_id(actor)
        if not who:
            return {"ok": False, "error": "missing_actor", "message": "actor is required."}
        cur_val = conn.execute(
            "SELECT unresolved FROM memories WHERE id = ?", (int(memory_id),)
        ).fetchone()
        if cur_val is None:
            return {"ok": False, "error": "not_found", "message": f"Memory {memory_id} not found."}
        if cur_val["unresolved"]:
            return {
                "ok": False,
                "error": "already_unresolved",
                "message": f"Memory {memory_id} already carries an unresolved line.",
            }
        conn.execute(
            "UPDATE memories SET unresolved = ? WHERE id = ?",
            (h["content"], int(memory_id)),
        )
        conn.execute(
            "INSERT INTO memory_history (memory_id, content, actor, reason, kind) "
            "VALUES (?, ?, ?, ?, 'unresolve')",
            (int(memory_id), h["content"], who, f"restore of history #{history_id}"),
        )
        conn.commit()
        return {"ok": True, "id": int(memory_id), "restored_from": int(history_id), "unresolved": h["content"]}
    if h["kind"] != "rewrite":
        return {
            "ok": False,
            "error": "not_restorable",
            "message": f"History entry #{history_id} (kind={h['kind']!r}) holds no text version to restore.",
        }
    out = memory_rewrite(
        conn,
        memory_id=int(memory_id),
        title=h["title"],
        content=h["content"],
        mem_type=h["mem_type"] or "episodic",
        actor=actor,
        reason=f"restore of history #{history_id}",
        force=True,
        embedder=embedder,
    )
    if out.get("ok"):
        out["restored_from"] = int(history_id)
    return out


def memory_resolve(
    conn: sqlite3.Connection,
    memory_id: int,
    actor: str,
    reason: str,
) -> dict:
    """Clear a memory's `unresolved` flag, recording the old value in `memory_history`."""
    who = db.norm_id(actor)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"ok": False, "error": "missing_reason", "message": "reason is required."}
    row = conn.execute(
        "SELECT unresolved FROM memories WHERE id = ?", (int(memory_id),)
    ).fetchone()
    if row is None:
        return {"ok": False, "error": "not_found", "message": f"Memory {memory_id} not found."}
    old = row["unresolved"]
    if old is None:
        return {"ok": True, "status": "already_clear", "id": int(memory_id)}
    conn.execute("UPDATE memories SET unresolved = NULL WHERE id = ?", (int(memory_id),))
    hid = conn.execute(
        "INSERT INTO memory_history (memory_id, content, actor, reason, kind) "
        "VALUES (?, ?, ?, ?, 'resolve')",
        (int(memory_id), old, who, reason.strip()),
    ).lastrowid
    conn.commit()
    return {
        "ok": True,
        "status": "resolved",
        "id": int(memory_id),
        "history_id": int(hid),
        "cleared": old,
        "by": who,
        "reason": reason.strip(),
    }


def memory_set_visibility(
    conn: sqlite3.Connection,
    memory_id: int,
    visibility: str,
    actor: str,
) -> dict:
    """Update a memory's courtesy visibility tier (`public` | `namespace` | `private`)."""
    who = db.norm_id(actor)
    vis = db.norm_id(visibility)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if vis not in db.VALID_VISIBILITIES:
        return {
            "ok": False,
            "error": "bad_visibility",
            "message": f"visibility must be one of {db.VALID_VISIBILITIES} (got {visibility!r})",
        }
    row = conn.execute(
        "SELECT visibility FROM memories WHERE id = ?", (int(memory_id),)
    ).fetchone()
    if row is None:
        return {"ok": False, "error": "not_found", "message": f"Memory {memory_id} not found."}
    was = row["visibility"]
    conn.execute("UPDATE memories SET visibility = ? WHERE id = ?", (vis, int(memory_id)))
    conn.execute(
        "INSERT INTO memory_history (memory_id, title, content, actor, reason, kind) "
        "VALUES (?, ?, ?, ?, ?, 'visibility')",
        (int(memory_id), vis, was, who, f"set to {vis}"),
    )
    conn.commit()
    return {"ok": True, "id": int(memory_id), "was": was, "visibility": vis, "by": who}


def memory_fold(
    conn: sqlite3.Connection,
    duplicate_id: int,
    held_id: int,
    actor: str,
    reason: str,
) -> dict:
    """Fold a confirmed duplicate into an older held memory (hides duplicate from similarity search)."""
    who = db.norm_id(actor)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"ok": False, "error": "missing_reason", "message": "reason is required."}
    did, hid = int(duplicate_id), int(held_id)
    if did == hid:
        return {"ok": False, "error": "self_fold", "message": "A memory cannot be folded into itself."}
    if conn.execute(
        "SELECT 1 FROM dedupe_overrides WHERE new_id = ? AND held_id = ?", (did, hid)
    ).fetchone():
        return {
            "ok": False,
            "error": "overridden",
            "message": f"Pair ({did}, {hid}) was previously unfolded (dedupe_overrides).",
        }
    n = conn.execute(
        "SELECT id, namespace, visibility, superseded_by, duplicate_of, retired_at FROM memories WHERE id = ?",
        (did,),
    ).fetchone()
    h = conn.execute(
        "SELECT id, namespace, visibility, superseded_by, duplicate_of, retired_at FROM memories WHERE id = ?",
        (hid,),
    ).fetchone()
    if n is None or h is None:
        return {"ok": False, "error": "not_found", "message": "One or both memory IDs not found."}
    if n["retired_at"] is not None or h["retired_at"] is not None:
        return {"ok": False, "error": "retired", "message": "Retired rows cannot be folded."}
    if n["superseded_by"] is not None or h["superseded_by"] is not None:
        return {"ok": False, "error": "superseded", "message": "Superseded rows cannot be folded."}
    if n["duplicate_of"] is not None or h["duplicate_of"] is not None:
        return {"ok": False, "error": "already_folded", "message": "One of the rows is already folded."}
    if conn.execute("SELECT 1 FROM memories WHERE duplicate_of = ? LIMIT 1", (did,)).fetchone():
        return {"ok": False, "error": "holds_copies", "message": "Duplicate row already holds folded copies."}
    if db.norm_id(n["namespace"]) != db.norm_id(h["namespace"]):
        return {"ok": False, "error": "namespace_mismatch", "message": "Folded rows must share the same namespace."}
    if n["visibility"] != h["visibility"]:
        return {"ok": False, "error": "visibility_mismatch", "message": "Folded rows must share the same visibility."}

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "UPDATE memories SET duplicate_of = ?, duplicate_marked_at = ?, duplicate_marked_by = ? WHERE id = ?",
        (hid, now, who, did),
    )
    conn.execute(
        "INSERT INTO dedupe_log (new_id, held_id, action, actor, reason) VALUES (?, ?, 'fold', ?, ?)",
        (did, hid, who, reason.strip()),
    )
    conn.commit()
    return {"ok": True, "id": did, "duplicate_of": hid, "by": who, "reason": reason.strip()}


def memory_unfold(
    conn: sqlite3.Connection,
    memory_id: int,
    actor: str,
    reason: str,
) -> dict:
    """Unfold a duplicate row and record a permanent override so sweeps never refold that pair."""
    who = db.norm_id(actor)
    if not who:
        return {"ok": False, "error": "missing_actor", "message": "actor is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"ok": False, "error": "missing_reason", "message": "reason is required."}
    mid = int(memory_id)
    row = conn.execute("SELECT duplicate_of FROM memories WHERE id = ?", (mid,)).fetchone()
    if row is None:
        return {"ok": False, "error": "not_found", "message": f"Memory {mid} not found."}
    held = row["duplicate_of"]
    if held is None:
        return {"ok": False, "error": "not_folded", "message": f"Memory {mid} is not folded."}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "UPDATE memories SET duplicate_of = NULL, duplicate_marked_at = NULL, duplicate_marked_by = NULL WHERE id = ?",
        (mid,),
    )
    conn.execute(
        "INSERT INTO dedupe_overrides (new_id, held_id, actor, at, reason) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(new_id, held_id) DO UPDATE SET actor = excluded.actor, at = excluded.at, reason = excluded.reason",
        (mid, held, who, now, reason.strip()),
    )
    conn.execute(
        "INSERT INTO dedupe_log (new_id, held_id, action, actor, reason) VALUES (?, ?, 'unfold', ?, ?)",
        (mid, held, who, reason.strip()),
    )
    conn.commit()
    return {"ok": True, "id": mid, "held_id": held, "by": who, "reason": reason.strip()}


def memory_delete(
    conn: sqlite3.Connection,
    memory_id: int,
    actor: str | None = None,
) -> dict:
    """Permanently delete a memory row, logging only metadata + content SHA-256."""
    mid = int(memory_id)
    row = conn.execute("SELECT id, content FROM memories WHERE id = ?", (mid,)).fetchone()
    if row is None:
        return {"success": False, "error": "not_found", "message": f"Memory {mid} not found."}
    digest = hashlib.sha256((row["content"] or "").encode("utf-8", "replace")).hexdigest()
    released = [
        r[0]
        for r in conn.execute("SELECT id FROM memories WHERE duplicate_of = ? ORDER BY id", (mid,)).fetchall()
    ]
    conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
    conn.execute(
        "UPDATE memory_deletions SET actor = ?, content_sha256 = ? "
        "WHERE id = (SELECT MAX(id) FROM memory_deletions WHERE memory_id = ?)",
        (db.norm_id(actor) or None, digest, mid),
    )
    conn.commit()
    out: dict = {"success": True, "deleted_id": mid}
    if released:
        out["released_duplicates"] = released
    return out
