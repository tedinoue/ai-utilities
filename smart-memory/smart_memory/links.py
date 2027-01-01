"""Directed weighted associative graph, 1-hop spreading activation, and formation link queue."""

from __future__ import annotations

import math
import sqlite3

from smart_memory import db, embedder as emb_mod

PUBLIC_OWNER = "public"
NAMESPACE_PREFIX = "namespace:"
AGENT_PREFIX = "agent:"

FLAG_PERSISTS = 1
FLAG_AUTOMATIC = 2

STRENGTH_MAX = 5.0
LINKED_S5_CAP = 15
LINKED_S34_CAP = 8
LINKED_WEAK_FALLBACK = 1
TITLE_CHARS = 150
WHY_CHARS = 300

QUEUE_RECENT_HOURS = 6
QUEUE_RECENT_MAX = 2
QUEUE_CAP_PER_OWNER = 500
QUEUE_EXCERPT_CHARS = 200

WHY_NOTE = "No `why` provided: include a brief one-line explanation of why the linked memory is useful."


def _clean_text(value: str | None, max_chars: int = WHY_CHARS) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    cleaned = " ".join(str(value).split())
    if not cleaned or cleaned.lower() in ("none", "null"):
        return None
    return cleaned[:max_chars]


def resolve_owner(
    caller: str,
    scope: str | None = None,
    caller_namespace: str | None = None,
) -> str:
    """Resolve link ownership from caller + scope.

    Scopes:
      - None / "" / "public": "public" (followed by every caller)
      - "private" / "personal" / "self" / "agent": "agent:<caller>"
      - "namespace": "namespace:<caller_namespace>"
      - "namespace:<name>" or "<name>": "namespace:<name>"
    """
    who = db.norm_id(caller)
    if not who:
        raise ValueError("caller is required to create or remove links")
    if scope is None:
        return PUBLIC_OWNER
    s = db.norm_id(scope)
    if s in ("", "public", "none", "null"):
        return PUBLIC_OWNER
    if s in ("private", "personal", "self", "agent"):
        return f"{AGENT_PREFIX}{who}"
    if s == "namespace":
        ns = db.norm_id(caller_namespace)
        if not ns:
            raise ValueError(
                "scope='namespace' requires caller_namespace (or pass scope='namespace:<name>')"
            )
        return f"{NAMESPACE_PREFIX}{ns}"
    if s.startswith(NAMESPACE_PREFIX):
        ns = s[len(NAMESPACE_PREFIX) :].strip()
        if not ns:
            raise ValueError("namespace scope cannot be empty")
        return f"{NAMESPACE_PREFIX}{ns}"
    if s.startswith(AGENT_PREFIX):
        ag = s[len(AGENT_PREFIX) :].strip()
        if not ag:
            raise ValueError("agent scope cannot be empty")
        return f"{AGENT_PREFIX}{ag}"
    return f"{NAMESPACE_PREFIX}{s}"


def followable_owners(
    caller: str | None = None,
    caller_namespace: str | None = None,
    all_owners: bool = False,
) -> list[str] | None:
    """Return owner keys whose outgoing links a reader follows, or None for all."""
    if all_owners:
        return None
    owners = [PUBLIC_OWNER]
    who = db.norm_id(caller)
    if who:
        owners.append(f"{AGENT_PREFIX}{who}")
    ns = db.norm_id(caller_namespace)
    if ns:
        owners.append(f"{NAMESPACE_PREFIX}{ns}")
    return owners


def _owner_clause(
    caller: str | None,
    caller_namespace: str | None,
    all_owners: bool = False,
) -> tuple[str, list]:
    owners = followable_owners(caller, caller_namespace, all_owners=all_owners)
    if owners is None:
        return "", []
    return f" AND l.owner IN ({','.join('?' * len(owners))})", owners


def memory_link(
    conn: sqlite3.Connection,
    from_id: int,
    to_id: int,
    caller: str,
    strength: float = 3.0,
    scope: str | None = None,
    caller_namespace: str | None = None,
    persists: bool = True,
    automatic: bool = False,
    why: str | None = None,
    include_private: bool = False,
    commit: bool = True,
) -> dict:
    """Create or update a directed weighted link `from_id -> to_id`."""
    try:
        fid = db.parse_id(from_id)
        tid = db.parse_id(to_id)
    except (TypeError, ValueError) as exc:
        return {"success": False, "error": "not_found", "message": str(exc)}
    if fid == tid:
        return {
            "success": False,
            "error": "self_link",
            "message": "A memory cannot link to itself.",
        }
    if isinstance(strength, bool):
        return {
            "success": False,
            "error": "bad_strength",
            "message": f"strength must be a number from 0 to {STRENGTH_MAX}",
        }
    try:
        s = float(strength)
    except (TypeError, ValueError):
        return {
            "success": False,
            "error": "bad_strength",
            "message": f"strength must be a number from 0 to {STRENGTH_MAX}",
        }
    if not math.isfinite(s) or not (0.0 <= s <= STRENGTH_MAX):
        return {
            "success": False,
            "error": "bad_strength",
            "message": f"strength must be between 0 and {STRENGTH_MAX} (got {strength!r})",
        }
    s = s + 0.0  # normalize -0.0 -> 0.0

    try:
        owner = resolve_owner(caller, scope=scope, caller_namespace=caller_namespace)
    except ValueError as exc:
        return {"success": False, "error": "bad_owner", "message": str(exc)}

    unseen = [
        mid
        for mid in (fid, tid)
        if not db.can_read_row(
            conn,
            mid,
            caller=caller,
            caller_namespace=caller_namespace,
            include_private=include_private,
        )
    ]
    if unseen:
        return {
            "success": False,
            "error": "not_found",
            "message": f"Memory {', '.join(map(str, unseen))} not found or not visible to caller.",
        }

    flags = (FLAG_PERSISTS if persists else 0) | (FLAG_AUTOMATIC if automatic else 0)
    w = _clean_text(why)
    existed = conn.execute(
        "SELECT strength, flags, why FROM memory_links WHERE from_id=? AND to_id=? AND owner=?",
        (fid, tid, owner),
    ).fetchone()
    conn.execute(
        "INSERT INTO memory_links (from_id, to_id, owner, strength, flags, why) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(from_id, to_id, owner) DO UPDATE SET "
        "strength = excluded.strength, flags = excluded.flags, "
        "why = COALESCE(excluded.why, memory_links.why)",
        (fid, tid, owner, s, flags, w),
    )
    if commit:
        conn.commit()
    out = {
        "success": True,
        "from_id": fid,
        "to_id": tid,
        "owner": owner,
        "strength": s,
        "flags": flags,
        "why": w if w is not None else (existed["why"] if existed else None),
        "updated" if existed else "created": True,
    }
    if w is None and (existed is None or existed["why"] is None):
        out["why_note"] = WHY_NOTE
    return out


def memory_unlink(
    conn: sqlite3.Connection,
    from_id: int,
    to_id: int,
    caller: str,
    scope: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
) -> dict:
    """Remove a directed link `from_id -> to_id` under the resolved owner."""
    try:
        fid = db.parse_id(from_id)
        tid = db.parse_id(to_id)
    except (TypeError, ValueError) as exc:
        return {"success": False, "error": "not_found", "message": str(exc)}
    try:
        owner = resolve_owner(caller, scope=scope, caller_namespace=caller_namespace)
    except ValueError as exc:
        return {"success": False, "error": "bad_owner", "message": str(exc)}

    unseen = [
        mid
        for mid in (fid, tid)
        if not db.can_read_row(
            conn,
            mid,
            caller=caller,
            caller_namespace=caller_namespace,
            include_private=include_private,
        )
    ]
    if unseen:
        return {
            "success": False,
            "error": "not_found",
            "message": f"No link {fid} -> {tid} owned by {owner} visible to caller.",
        }

    deleted = conn.execute(
        "DELETE FROM memory_links WHERE from_id=? AND to_id=? AND owner=?",
        (fid, tid, owner),
    ).rowcount
    conn.commit()
    if not deleted:
        others = [
            o
            for o in (followable_owners(caller, caller_namespace) or [])
            if o != owner
        ]
        if others:
            found = [
                r[0]
                for r in conn.execute(
                    f"SELECT owner FROM memory_links WHERE from_id=? AND to_id=? "
                    f"AND owner IN ({','.join('?' * len(others))})",
                    [fid, tid] + others,
                ).fetchall()
            ]
            if found:
                return {
                    "success": False,
                    "error": "not_found",
                    "message": (
                        f"No link {fid} -> {tid} owned by {owner}; "
                        f"found under {', '.join(found)} — specify matching scope to remove it."
                    ),
                }
        return {
            "success": False,
            "error": "not_found",
            "message": f"No link {fid} -> {tid} owned by {owner}.",
        }
    return {
        "success": True,
        "from_id": fid,
        "to_id": tid,
        "owner": owner,
        "deleted": True,
    }


def memory_links(
    conn: sqlite3.Connection,
    memory_id: int,
    caller: str | None = None,
    caller_namespace: str | None = None,
    all_owners: bool = False,
    include_private: bool = False,
) -> dict:
    """List incoming and outgoing directed links for a single memory."""
    try:
        mid = db.parse_id(memory_id)
    except (TypeError, ValueError) as exc:
        return {"success": False, "error": "not_found", "message": str(exc)}
    if conn.execute("SELECT 1 FROM memories WHERE id = ?", (mid,)).fetchone() is None:
        return {"success": False, "error": "not_found", "message": f"Memory {mid} not found."}

    oc, op = _owner_clause(caller, caller_namespace, all_owners=all_owners)
    vis_a, vpa = db.visible_clause("ma", caller, caller_namespace, include_private=include_private)
    vis_b, vpb = db.visible_clause("mb", caller, caller_namespace, include_private=include_private)
    live = db.live_clause("ma") + db.live_clause("mb")

    base_q = (
        "SELECT l.from_id, l.to_id, l.strength, l.owner, l.flags, ma.title, mb.title, l.why "
        "FROM memory_links l "
        "JOIN memories ma ON ma.id = l.from_id "
        "JOIN memories mb ON mb.id = l.to_id "
        "WHERE {col} = ?" + oc + vis_a + vis_b + live +
        " ORDER BY l.strength DESC, l.from_id, l.to_id"
    )

    def _fetch_dir(col: str, other_title_idx: int, other_id_idx: int) -> list[dict]:
        rows = conn.execute(
            base_q.format(col=col), [mid] + op + vpa + vpb
        ).fetchall()
        return [
            {
                "id": r[other_id_idx],
                "title": r[other_title_idx],
                "strength": r[2],
                "owner": r[3],
                "persists": bool(r[4] & FLAG_PERSISTS),
                "automatic": bool(r[4] & FLAG_AUTOMATIC),
                "why": r[7],
            }
            for r in rows
        ]

    out_links = _fetch_dir("l.from_id", 6, 1)
    in_links = _fetch_dir("l.to_id", 5, 0)
    res: dict = {
        "success": True,
        "id": mid,
        "out": out_links,
        "in": in_links,
        "count": len(out_links) + len(in_links),
        "hidden": 0,
    }
    if oc:
        nc = f" AND l.owner NOT IN ({','.join('?' * len(op))})" if op else ""
        hidden = conn.execute(
            "SELECT COUNT(*) FROM memory_links l "
            "JOIN memories ma ON ma.id = l.from_id "
            "JOIN memories mb ON mb.id = l.to_id "
            f"WHERE (l.from_id = ? OR l.to_id = ?){nc}{live}",
            [mid, mid] + op,
        ).fetchone()[0]
        res["hidden"] = hidden
        if hidden > 0:
            res["hidden_note"] = (
                f"{hidden} additional link(s) exist under owners you do not follow; "
                "pass all_owners=True to inspect every owner's links."
            )
    return res


def memory_graph(
    conn: sqlite3.Connection,
    min_strength: float = 0.0,
    owner: str | None = None,
) -> dict:
    """Return compact edge list `[from_id, to_id, strength, owner, persists, automatic, why]`."""
    if isinstance(min_strength, bool):
        return {
            "success": False,
            "error": "bad_argument",
            "message": f"min_strength must be a finite number >= 0 (got {min_strength!r})",
        }
    try:
        ms = float(min_strength)
        if not math.isfinite(ms) or ms < 0.0:
            raise ValueError
    except (TypeError, ValueError):
        return {
            "success": False,
            "error": "bad_argument",
            "message": f"min_strength must be a finite number >= 0 (got {min_strength!r})",
        }
    sql = (
        "SELECT l.from_id, l.to_id, l.strength, l.owner, l.flags, l.why "
        "FROM memory_links l "
        "JOIN memories ma ON ma.id = l.from_id "
        "JOIN memories mb ON mb.id = l.to_id "
        "WHERE l.strength >= ?" + db.live_clause("ma") + db.live_clause("mb")
    )
    params: list = [ms]
    if owner:
        sql += " AND l.owner = ?"
        params.append(db.norm_id(owner))
    sql += " ORDER BY l.from_id, l.to_id, l.owner"
    rows = [
        [r[0], r[1], r[2], r[3], bool(r[4] & FLAG_PERSISTS), bool(r[4] & FLAG_AUTOMATIC), r[5]]
        for r in conn.execute(sql, params).fetchall()
    ]
    return {
        "success": True,
        "columns": ["from_id", "to_id", "strength", "owner", "persists", "automatic", "why"],
        "count": len(rows),
        "links": rows,
    }


# ---------- 1-hop strength-tiered spreading activation ----------


def _tied_in_tier(entries: list[dict], cap: int) -> list[int]:
    if cap <= 0 or len(entries) < 2:
        return []
    by_s: dict[float, list[int]] = {}
    for e in entries:
        by_s.setdefault(e["strength"], []).append(e["id"])
    out: list[int] = []
    taken = 0
    for s in sorted(by_s, reverse=True):
        if taken >= cap:
            break
        ids = by_s[s]
        if len(ids) >= 2:
            out.extend(ids)
        taken += len(ids)
    return out


def _tied_candidate_ids(by_fid: dict[int, list[dict]]) -> list[int]:
    cands: set[int] = set()
    for lst in by_fid.values():
        if len(lst) < 2:
            continue
        s5 = [e for e in lst if e["strength"] >= 5]
        s34 = [e for e in lst if 3 <= e["strength"] < 5]
        if s5 or s34:
            cands.update(_tied_in_tier(s5, LINKED_S5_CAP))
            cands.update(_tied_in_tier(s34, LINKED_S34_CAP))
        else:
            cands.update(_tied_in_tier([e for e in lst if e["strength"] < 3], LINKED_WEAK_FALLBACK))
    return sorted(cands)


def _neighbor_sims(
    conn: sqlite3.Connection,
    by_fid: dict[int, list[dict]],
    query: str | None = None,
    query_vec=None,
    embedder: emb_mod.Embedder | None = None,
) -> dict[int, float]:
    if query_vec is None and not (isinstance(query, str) and query.strip()):
        return {}
    cand_ids = _tied_candidate_ids(by_fid)
    if not cand_ids:
        return {}
    try:
        emb = embedder or emb_mod.get_embedder()
        qvec = emb.embed_one(query) if query_vec is None else query_vec
        qnorm = emb_mod.vec_norm(qvec)
        if not math.isfinite(qnorm) or qnorm <= 0.0:
            return {}
        expected_bytes = emb_mod.vec_dim(qvec) * 4
        sims: dict[int, float] = {}
        for start in range(0, len(cand_ids), 900):
            part = cand_ids[start : start + 900]
            rows = conn.execute(
                f"SELECT entry_id, embedding FROM memory_embeddings "
                f"WHERE entry_id IN ({','.join('?' * len(part))})",
                part,
            ).fetchall()
            for eid, blob in rows:
                if not isinstance(blob, (bytes, bytearray, memoryview)):
                    continue
                if len(blob) != expected_bytes:
                    continue
                vec = emb_mod.decode_blob(blob)
                vnorm = emb_mod.vec_norm(vec)
                if not math.isfinite(vnorm) or vnorm <= 0.0:
                    continue
                val = emb_mod.dot_vec(vec, qvec) / (vnorm * qnorm)
                if math.isfinite(val):
                    sims[eid] = val
        return sims
    except Exception:
        return {}


def _select_linked(entries: list[dict], sims: dict[int, float] | None = None) -> list[dict]:
    """Strength-tiered neighbor cap:
      - strength >= 5: up to LINKED_S5_CAP
      - strength 3..4: up to LINKED_S34_CAP
      - strength 1..2: up to LINKED_WEAK_FALLBACK only when no stronger links exist
    """
    if sims and any(e["id"] in sims for e in entries):
        ordered = sorted(
            entries,
            key=lambda e: (-e["strength"], 0 if e["id"] in sims else 1, -sims.get(e["id"], 0.0)),
        )
    else:
        ordered = entries
    s5 = [e for e in ordered if e["strength"] >= 5][:LINKED_S5_CAP]
    s34 = [e for e in ordered if 3 <= e["strength"] < 5][:LINKED_S34_CAP]
    if s5 or s34:
        return s5 + s34
    return [e for e in ordered if e["strength"] < 3][:LINKED_WEAK_FALLBACK]


def _resolve_current_neighbors(
    conn: sqlite3.Connection,
    raw_by_fid: dict[int, list[dict]],
    held_ids: set[int],
    caller: str | None,
    caller_namespace: str | None,
    include_private: bool,
    query: str | None,
    query_vec,
    embedder: emb_mod.Embedder | None,
) -> tuple[dict[int, list[dict]], dict[int, int]]:
    vs, vp = db.stand_in_clause("", caller, caller_namespace, include_private=include_private)
    tip_of = db.ChainTips(conn)
    needed_tips: set[int] = set()
    resolved_tips: dict[int, int | None] = {}

    for fid, lst in raw_by_fid.items():
        for e in lst:
            if e.get("superseded_by") is not None:
                eid = e["id"]
                if eid not in resolved_tips:
                    resolved_tips[eid] = tip_of(eid)
                tip = resolved_tips[eid]
                if tip is not None and tip not in held_ids and tip != fid:
                    needed_tips.add(tip)

    tip_titles: dict[int, str] = {}
    if needed_tips:
        tip_list = list(needed_tips)
        step = max(1, 900 - len(vp))
        for start in range(0, len(tip_list), step):
            part = tip_list[start : start + step]
            for r in conn.execute(
                f"SELECT id, title FROM memories WHERE id IN ({','.join('?' * len(part))}){vs}",
                part + vp,
            ).fetchall():
                tip_titles[r[0]] = r[1] or ""

    resolved: dict[int, list[dict]] = {}
    totals: dict[int, int] = {}
    for fid, lst in raw_by_fid.items():
        new_list: list[dict] = []
        have: set[int] = set()
        for e in lst:
            if e.get("superseded_by") is None:
                if e["id"] not in have:
                    new_list.append(e)
                    have.add(e["id"])
                continue
            tip = resolved_tips.get(e["id"])
            if tip is None or tip in held_ids or tip == fid or tip in have or tip not in tip_titles:
                continue
            t = tip_titles[tip]
            entry = {
                "id": tip,
                "title": t if len(t) <= TITLE_CHARS else t[: TITLE_CHARS - 1] + "…",
                "strength": e["strength"],
                "owner": e["owner"],
                "stands_for_superseded": 1,
            }
            if e.get("why"):
                entry["why"] = e["why"]
            new_list.append(entry)
            have.add(tip)
        totals[fid] = len(new_list)
        resolved[fid] = new_list

    sims = _neighbor_sims(conn, resolved, query=query, query_vec=query_vec, embedder=embedder)
    out: dict[int, list[dict]] = {}
    for fid, lst in resolved.items():
        picked = _select_linked(lst, sims=sims)
        if picked:
            out[fid] = picked
    return out, totals


def attach_links(
    conn: sqlite3.Connection,
    memories: list[dict],
    caller: str | None = None,
    caller_namespace: str | None = None,
    current_only: bool = False,
    include_private: bool = False,
    query: str | None = None,
    query_vec=None,
    embedder: emb_mod.Embedder | None = None,
) -> str | None:
    """Attach 1-hop strength-tiered linked neighbors onto recalled memory dicts in place.

    Respects caller visibility and (when `current_only=True`) substitutes superseded
    neighbors with their live, visible chain tip. Never adds, removes, or reorders hits.
    """
    if not memories:
        return None
    mem_rows = [
        d for d in memories
        if isinstance(d, dict) and d.get("id") is not None and d.get("source", "memories") == "memories"
    ]
    if not mem_rows:
        return None
    ids = [int(d["id"]) for d in mem_rows]
    try:
        oc, op = _owner_clause(caller, caller_namespace)
        tv, tvp = db.visible_clause("mt", caller, caller_namespace, include_private=include_private)
        rows = conn.execute(
            "SELECT l.from_id, l.to_id, l.strength, l.owner, mt.title, mt.superseded_by, l.why "
            "FROM memory_links l "
            "JOIN memories mf ON mf.id = l.from_id "
            "JOIN memories mt ON mt.id = l.to_id "
            f"WHERE l.from_id IN ({','.join('?' * len(ids))}) AND l.strength >= 1.0"
            + oc
            + db.live_clause("mf")
            + db.held_clause("mt")
            + tv
            + " ORDER BY l.from_id, l.strength DESC, l.to_id, (l.why IS NULL), l.owner",
            ids + op + tvp,
        ).fetchall()

        all_entries: dict[int, list[dict]] = {}
        seen: dict[int, set[int]] = {}
        for r in rows:
            fid, tid = r[0], r[1]
            s = seen.setdefault(fid, set())
            if tid in s:
                continue
            s.add(tid)
            t = r[4] or ""
            entry: dict = {
                "id": tid,
                "title": t if len(t) <= TITLE_CHARS else t[: TITLE_CHARS - 1] + "…",
                "strength": r[2],
                "owner": r[3],
            }
            if r[6]:
                entry["why"] = r[6]
            if r[5] is not None:
                entry["superseded_by"] = r[5]
            all_entries.setdefault(fid, []).append(entry)

        if current_only:
            got, totals = _resolve_current_neighbors(
                conn,
                all_entries,
                held_ids=set(ids),
                caller=caller,
                caller_namespace=caller_namespace,
                include_private=include_private,
                query=query,
                query_vec=query_vec,
                embedder=embedder,
            )
        else:
            sims = _neighbor_sims(conn, all_entries, query=query, query_vec=query_vec, embedder=embedder)
            got = {}
            for fid, lst in all_entries.items():
                picked = _select_linked(lst, sims=sims)
                if picked:
                    got[fid] = picked
            totals = {fid: len(s) for fid, s in seen.items()}

        # Count outgoing links hidden behind unfollowed owners for rows with no shown links
        unshown = sorted({mid for mid in ids if not got.get(mid)})
        hidden_out: dict[int, int] = {}
        if unshown and oc:
            nc = f" AND l.owner NOT IN ({','.join('?' * len(op))})" if op else ""
            for fid, cnt in conn.execute(
                "SELECT l.from_id, COUNT(DISTINCT l.to_id) FROM memory_links l "
                "JOIN memories mf ON mf.id = l.from_id "
                "JOIN memories mt ON mt.id = l.to_id "
                f"WHERE l.from_id IN ({','.join('?' * len(unshown))}) AND l.strength >= 1.0"
                + nc
                + db.live_clause("mf")
                + db.held_clause("mt")
                + tv
                + " GROUP BY l.from_id",
                unshown + op + tvp,
            ).fetchall():
                if cnt:
                    hidden_out[fid] = cnt
    except sqlite3.Error as exc:
        return f"{exc.__class__.__name__}: {exc}"

    for d in mem_rows:
        mid = int(d["id"])
        shown = got.get(mid)
        if shown:
            d["linked"] = shown
        elif hidden_out.get(mid, 0) > 0:
            d["linked_hidden"] = hidden_out[mid]
        if totals.get(mid, 0) > len(shown or ()):
            d["linked_total"] = totals[mid]
    return None


# ---------- Formation link queue ----------


def _queue_owner(author: str | None) -> str | None:
    parts = [db.norm_id(p) for p in (author or "").split(",") if db.norm_id(p)]
    return parts[0] if parts else None


def _linked_either_way(
    conn: sqlite3.Connection,
    owners: list[str],
    a: int,
    b: int,
) -> bool:
    return (
        conn.execute(
            f"SELECT 1 FROM memory_links WHERE owner IN ({','.join('?' * len(owners))}) "
            "AND ((from_id = ? AND to_id = ?) OR (from_id = ? AND to_id = ?)) LIMIT 1",
            list(owners) + [a, b, b, a],
        ).fetchone()
        is not None
    )


def _queued_either_way(conn: sqlite3.Connection, owner: str, a: int, b: int) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM link_queue WHERE owner = ? "
            "AND ((new_id = ? AND cand_id = ?) OR (new_id = ? AND cand_id = ?)) LIMIT 1",
            (owner, a, b, b, a),
        ).fetchone()
        is not None
    )


def _not_retired_queue_sql() -> str:
    return (
        " AND NOT EXISTS (SELECT 1 FROM memories m "
        "WHERE m.id IN (q.new_id, q.cand_id) AND m.retired_at IS NOT NULL)"
    )


def _shown_counts(conn: sqlite3.Connection, owner: str) -> dict:
    total = conn.execute(
        "SELECT COUNT(*) FROM link_queue WHERE owner = ?", (owner,)
    ).fetchone()[0]
    shown = conn.execute(
        "SELECT COUNT(*) FROM link_queue q WHERE q.owner = ?" + _not_retired_queue_sql(),
        (owner,),
    ).fetchone()[0]
    out = {"waiting": shown}
    if total > shown:
        out["hidden_retired"] = total - shown
    return out


def enqueue_candidates(
    conn: sqlite3.Connection,
    new_id: int,
    author: str,
    near_ids: list[int],
    caller_namespace: str | None = None,
) -> dict | None:
    """Enqueue candidate associative pairs at save time (top near + recent same-author saves)."""
    owner = _queue_owner(author)
    if not owner:
        return None
    vs, vp = db.visible_clause("m", owner, caller_namespace)
    recent_rows = conn.execute(
        "SELECT m.id, m.tags, m.content FROM memories m "
        "WHERE m.id != ? AND m.superseded_by IS NULL "
        "AND LOWER(TRIM(m.author)) = ? "
        f"AND m.created_at >= datetime('now', ?){vs}{db.live_clause('m')} "
        "ORDER BY m.id DESC LIMIT ?",
        [new_id, owner, f"-{QUEUE_RECENT_HOURS} hours"] + vp + [QUEUE_RECENT_MAX + 5],
    ).fetchall()
    recent_ids = [
        r[0]
        for r in recent_rows
        if not emb_mod.is_credential_row(r[1] or "", r[2] or "")
    ][:QUEUE_RECENT_MAX]

    cands = [(cid, "near") for cid in near_ids] + [(cid, "recent") for cid in recent_ids]
    owners = followable_owners(owner, caller_namespace) or [PUBLIC_OWNER, f"{AGENT_PREFIX}{owner}"]
    queued = 0
    seen: set[int] = set()
    for cid, reason in cands:
        if cid == new_id or cid in seen:
            continue
        seen.add(cid)
        if not db.can_read_row(conn, cid, caller=owner, caller_namespace=caller_namespace):
            continue
        if _linked_either_way(conn, owners, new_id, cid) or _queued_either_way(conn, owner, new_id, cid):
            continue
        conn.execute(
            "INSERT OR IGNORE INTO link_queue (owner, new_id, cand_id, reason) VALUES (?, ?, ?, ?)",
            (owner, new_id, cid, reason),
        )
        queued += 1

    total = conn.execute(
        "SELECT COUNT(*) FROM link_queue WHERE owner = ?", (owner,)
    ).fetchone()[0]
    over = total - QUEUE_CAP_PER_OWNER
    if over > 0:
        conn.execute(
            "DELETE FROM link_queue WHERE rowid IN ("
            "SELECT rowid FROM link_queue WHERE owner = ? ORDER BY rowid LIMIT ?)",
            (owner, over),
        )
    conn.commit()
    return {"queued": queued, "owner": owner, **_shown_counts(conn, owner)}


def _queue_end_excerpt(conn: sqlite3.Connection, mem_id: int) -> dict | None:
    row = conn.execute(
        "SELECT id, title, content, superseded_by FROM memories WHERE id = ?", (mem_id,)
    ).fetchone()
    if row is None:
        return None
    c = row["content"] or ""
    entry: dict = {
        "id": row["id"],
        "title": row["title"],
        "opening": c if len(c) <= QUEUE_EXCERPT_CHARS else c[: QUEUE_EXCERPT_CHARS - 1] + "…",
    }
    if row["superseded_by"] is not None:
        entry["superseded_by"] = row["superseded_by"]
    return entry


def list_link_queue(
    conn: sqlite3.Connection,
    caller: str,
    caller_namespace: str | None = None,
    limit: int = 20,
) -> dict:
    """List pending candidate pairs in `caller`'s formation link queue."""
    owner = db.norm_id(caller)
    if not owner:
        return {"success": False, "error": "missing_caller", "message": "caller is required."}
    try:
        lim = max(1, min(int(limit), 100))
    except (TypeError, ValueError):
        lim = 20

    owners = followable_owners(owner, caller_namespace) or [PUBLIC_OWNER, f"{AGENT_PREFIX}{owner}"]
    pruned = conn.execute(
        f"DELETE FROM link_queue WHERE owner = ? AND EXISTS ("
        f"SELECT 1 FROM memory_links l WHERE l.owner IN ({','.join('?' * len(owners))}) AND ("
        "(l.from_id = link_queue.new_id AND l.to_id = link_queue.cand_id) "
        "OR (l.from_id = link_queue.cand_id AND l.to_id = link_queue.new_id)))",
        [owner] + list(owners),
    ).rowcount
    if pruned:
        conn.commit()

    rows = conn.execute(
        "SELECT q.new_id, q.cand_id, q.reason FROM link_queue q "
        "WHERE q.owner = ?" + _not_retired_queue_sql() + " ORDER BY q.rowid",
        (owner,),
    ).fetchall()
    pairs: list[dict] = []
    for a, b, reason in rows:
        if len(pairs) >= lim:
            break
        if not (
            db.can_read_row(conn, a, caller=owner, caller_namespace=caller_namespace)
            and db.can_read_row(conn, b, caller=owner, caller_namespace=caller_namespace)
        ):
            continue
        ea = _queue_end_excerpt(conn, a)
        eb = _queue_end_excerpt(conn, b)
        if ea and eb:
            pairs.append({"new": ea, "cand": eb, "reason": reason})
    return {
        "success": True,
        "owner": owner,
        "pairs": pairs,
        "shown": len(pairs),
        **_shown_counts(conn, owner),
    }


def _truthy(val) -> bool:
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(val)


def settle_link_queue(
    conn: sqlite3.Connection,
    caller: str,
    decisions: list[dict],
    caller_namespace: str | None = None,
) -> dict:
    """Settle queued candidate pairs by creating directional links or dismissing them."""
    owner = db.norm_id(caller)
    if not owner:
        return {"success": False, "error": "missing_caller", "message": "caller is required."}
    if not isinstance(decisions, list):
        return {
            "success": False,
            "error": "bad_decisions",
            "message": "decisions must be a list of {new_id, cand_id, a_to_b?, b_to_a?, why?, scope?, persists?}",
        }
    made, dismissed, refused = [], [], []
    for d in decisions:
        if not isinstance(d, dict):
            refused.append({"decision": d, "error": "bad_decision"})
            continue
        try:
            a = db.parse_id(d.get("new_id"))
            b = db.parse_id(d.get("cand_id"))
        except (TypeError, ValueError):
            refused.append({"new_id": d.get("new_id"), "cand_id": d.get("cand_id"), "error": "not_queued"})
            continue
        row = conn.execute(
            "SELECT rowid FROM link_queue WHERE owner = ? AND new_id = ? AND cand_id = ?",
            (owner, a, b),
        ).fetchone()
        if row is None:
            refused.append({"new_id": a, "cand_id": b, "error": "not_queued"})
            continue

        dirs = [(a, b, d.get("a_to_b")), (b, a, d.get("b_to_a"))]
        did, bad = [], []
        for f, t, s in dirs:
            if s is None:
                continue
            r = memory_link(
                conn,
                from_id=f,
                to_id=t,
                caller=owner,
                strength=s,
                scope=d.get("scope"),
                caller_namespace=caller_namespace,
                persists=_truthy(d.get("persists", False)),
                automatic=False,
                why=d.get("why"),
                commit=False,
            )
            if r.get("success"):
                did.append(
                    {"from_id": f, "to_id": t, "strength": r["strength"], "owner": r["owner"], "why": r.get("why")}
                )
            else:
                bad.append({"from_id": f, "to_id": t, "error": r.get("error"), "message": r.get("message")})

        refused.extend(bad)
        made.extend(did)
        if bad:
            continue
        conn.execute("DELETE FROM link_queue WHERE rowid = ?", (row[0],))
        conn.commit()
        if not did:
            dismissed.append({"new_id": a, "cand_id": b})

    conn.commit()
    return {
        "success": True,
        "made": made,
        "dismissed": dismissed,
        "refused": refused,
        **_shown_counts(conn, owner),
    }
