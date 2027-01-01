"""Per-scope nonsense-probe calibrated multi-corpus recall.

Design guarantees:
1. Raw cosine similarity ranking (never multiplied by age or importance decay).
2. Per-scope nonsense-probe calibration into explicit confidence bands:
   strong / moderate / weak / none.
3. Explicit `searched` provenance: eligible counts, coverage date windows,
   screened counts, unindexed vs declined_by_design counts, per-source caps,
   rank inversion, and complete/error status.
"""

from __future__ import annotations

import sqlite3
import time

from smart_memory import db, embedder as emb_mod, links, procedures, search as search_mod

CALIBRATION_PROBES: tuple[str, ...] = (
    "nineteenth century belgian tariff schedules",
    "orchid repotting and bark medium",
    "cricket scoring rules and the follow-on",
    "roof shingle grades and underlayment",
    "peru train timetables in winter",
)

REACHES: dict[str, tuple[str, ...]] = {
    "all": ("memories", "procedures"),
    "memories": ("memories",),
    "procedures": ("procedures",),
}

_BAND_CACHE: dict[tuple, tuple[float, tuple[float, float]]] = {}
_BAND_TTL = 600.0
_BAND_MAX = 128


def clear_band_cache() -> None:
    """Clear cached per-scope nonsense calibration bands."""
    _BAND_CACHE.clear()


def strong_threshold(noise_mean: float, noise_max: float) -> float:
    """Compute the upper transition threshold above `noise_max` for 'strong' hits."""
    if noise_max <= 0.0:
        return 0.25
    margin = max(0.04, 0.5 * (noise_max - noise_mean))
    return noise_max + margin


def classify_band(sim: float, noise_mean: float, noise_max: float) -> str:
    """Classify a cosine similarity against the caller's per-scope nonsense band.

    Returns one of: 'strong', 'moderate', 'weak', 'none'.
    """
    if noise_max <= 0.0:
        if sim >= 0.25:
            return "strong"
        if sim >= 0.10:
            return "moderate"
        if sim > 0.0:
            return "weak"
        return "none"
    strong_cut = strong_threshold(noise_mean, noise_max)
    if sim > strong_cut:
        return "strong"
    if sim > noise_max:
        return "moderate"
    if sim >= noise_mean:
        return "weak"
    return "none"


def _fetch_memories(
    conn: sqlite3.Connection,
    query_vec,
    caller: str | None,
    caller_namespace: str | None,
    namespace: str | None,
    include_private: bool,
    embedder: emb_mod.Embedder,
) -> tuple[list[dict], int, str | None, int, int, str | None]:
    expected_bytes = emb_mod.vec_dim(query_vec) * 4
    sql = (
        "SELECT m.id, m.title, m.content, m.tags, m.namespace, m.author, "
        "       m.session_date, m.created_at, m.superseded_by, e.embedding "
        "FROM memories m JOIN memory_embeddings e ON e.entry_id = m.id "
        "WHERE 1=1"
    )
    params: list = []
    if namespace and db.norm_id(namespace) != "all":
        sql += " AND LOWER(m.namespace) = ?"
        params.append(db.norm_id(namespace))
    vs, vp = db.visible_clause("m", caller, caller_namespace, include_private=include_private)
    sql += vs + db.held_clause("m")
    params.extend(vp)

    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        return [], 0, f"memories: {type(exc).__name__}: {exc}", 0, 0, None

    if not rows:
        return [], 0, None, 0, 0, None

    valid_rows = []
    vecs = []
    dates: list[str] = []
    for r in rows:
        blob = r["embedding"]
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != expected_bytes:
            continue
        valid_rows.append(r)
        vecs.append(emb_mod.decode_blob(blob))
        d = (r["session_date"] or r["created_at"] or "")[:10]
        if d:
            dates.append(d)

    if not valid_rows:
        return [], 0, None, 0, 0, None

    coverage = f"{min(dates)}..{max(dates)}" if dates else None
    sims = emb_mod.batch_dots(vecs, query_vec)
    row_sims = list(sims)

    chunk_best = emb_mod.chunk_max_sims(
        conn, query_vec, entry_ids=[r["id"] for r in valid_rows], model_id=embedder.model_id
    )
    if chunk_best:
        for i, r in enumerate(valid_rows):
            cs = chunk_best.get(r["id"])
            if cs is not None and cs > sims[i]:
                sims[i] = cs

    hits: list[dict] = []
    screened_cred = 0
    screened_empty = 0
    for i, r in enumerate(valid_rows):
        title = r["title"] or ""
        body = r["content"] or ""
        tags = r["tags"] or ""
        if emb_mod.is_credential_row(tags, body):
            screened_cred += 1
            continue
        if not emb_mod.has_content(f"{title} {body}"):
            screened_empty += 1
            continue
        hits.append(
            {
                "source": "memories",
                "kind": "curated",
                "id": int(r["id"]),
                "namespace": r["namespace"],
                "author": r["author"],
                "title": title,
                "content": body,
                "sim": float(sims[i]),
                "_row_sim": float(row_sims[i]),
            }
        )
    return hits, len(valid_rows), None, screened_cred, screened_empty, coverage


def _fetch_procedures(
    conn: sqlite3.Connection,
    query_vec,
    namespace: str | None,
) -> tuple[list[dict], int, str | None, int, int, str | None]:
    expected_bytes = emb_mod.vec_dim(query_vec) * 4
    where = "1=1"
    params: list = []
    if namespace and db.norm_id(namespace) != "all":
        where = "(p.namespace IS NULL OR LOWER(p.namespace) = ?)"
        params.append(db.norm_id(namespace))

    try:
        rows = conn.execute(
            f"SELECT {', '.join('p.' + c for c in procedures._COLS)}, e.embedding "
            "FROM procedures p JOIN proc_embeddings e ON e.proc_id = p.id "
            f"WHERE {where}",
            params,
        ).fetchall()
    except sqlite3.Error as exc:
        return [], 0, f"procedures: {type(exc).__name__}: {exc}", 0, 0, None

    if not rows:
        return [], 0, None, 0, 0, None

    valid_entries = []
    vecs = []
    dates: list[str] = []
    for r in rows:
        blob = r[len(procedures._COLS)]
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != expected_bytes:
            continue
        entry = procedures._row_dict(r[: len(procedures._COLS)])
        valid_entries.append(entry)
        vecs.append(emb_mod.decode_blob(blob))
        d = (entry.get("updated_at") or entry.get("created_at") or "")[:10]
        if d:
            dates.append(d)

    if not valid_entries:
        return [], 0, None, 0, 0, None

    coverage = f"{min(dates)}..{max(dates)}" if dates else None
    sims = emb_mod.batch_dots(vecs, query_vec)
    hits: list[dict] = []
    screened_empty = 0
    for i, entry in enumerate(valid_entries):
        title = entry["title"] or ""
        body = entry["content"] or ""
        if not emb_mod.has_content(f"{title} {body}"):
            screened_empty += 1
            continue
        hits.append(
            {
                "source": "procedures",
                "kind": entry["type"],
                "id": int(entry["id"]),
                "namespace": entry["namespace"],
                "author": entry["author"],
                "title": title,
                "content": body,
                "freshness": procedures.freshness_note(entry),
                "sim": float(sims[i]),
            }
        )
    return hits, len(valid_entries), None, 0, screened_empty, coverage


def _current_in_place(
    conn: sqlite3.Connection,
    hits: list[dict],
    caller: str | None,
    caller_namespace: str | None,
    include_private: bool,
    query_vec,
) -> tuple[list[dict], list[tuple[float, float]]]:
    sup = db.superseded_of(conn, [h["id"] for h in hits])
    if not sup:
        return hits, []
    expected_bytes = emb_mod.vec_dim(query_vec) * 4
    by_id = {h["id"]: h for h in hits if h["id"] not in sup}
    out = [h for h in hits if h["id"] not in sup]
    left: list[tuple[float, float]] = []
    vs, vp = db.stand_in_clause("m", caller, caller_namespace, include_private=include_private)
    tip_of = db.ChainTips(conn)

    for h in hits:
        if h["id"] not in sup:
            continue
        h_row = h.get("_row_sim", h["sim"])
        left.append((h["sim"], h_row))
        tid = tip_of(h["id"])
        if tid is None:
            continue
        tip = by_id.get(tid)
        if tip is None:
            r = conn.execute(
                "SELECT m.id, m.title, m.content, m.tags, m.namespace, m.author, e.embedding "
                "FROM memories m LEFT JOIN memory_embeddings e ON e.entry_id = m.id "
                f"WHERE m.id = ?{vs}",
                [tid] + vp,
            ).fetchone()
            if r is None:
                continue
            if emb_mod.is_credential_row(r["tags"] or "", r["content"] or ""):
                continue
            if not emb_mod.has_content(f"{r['title'] or ''} {r['content'] or ''}"):
                continue
            blob = r["embedding"]
            own = (
                emb_mod.dot_vec(emb_mod.decode_blob(blob), query_vec)
                if isinstance(blob, (bytes, bytearray, memoryview)) and len(blob) == expected_bytes
                else None
            )
            tip = {
                "source": "memories",
                "kind": "curated",
                "id": int(r["id"]),
                "namespace": r["namespace"],
                "author": r["author"],
                "title": r["title"] or "",
                "content": r["content"] or "",
                "sim": own if own is not None else h["sim"],
                "_row_sim": own if own is not None else h_row,
                "own_sim": own,
                "outside_scope": True,
            }
            by_id[tid] = tip
            out.append(tip)
        tip.setdefault("_stood", []).append((h["sim"], h_row))
        tip.setdefault("own_sim", tip["sim"])
        tip_row = tip.get("_row_sim", tip["sim"])
        tip["sim"] = max(tip["sim"], h["sim"])
        tip["_row_sim"] = max(tip_row, h_row)
    return out, left


def _rank_with_memory_head(hits: list[dict]) -> list[dict]:
    mems = [h for h in hits if h.get("source") == "memories"]
    head_n = min(search_mod.MMR_HEAD_SLOTS, len(mems))
    if len(mems) <= 1 or head_n <= 0:
        return sorted(hits, key=lambda h: -h["sim"])
    head_mems = sorted(
        mems, key=lambda h: (-h.get("_row_sim", h["sim"]), -h["sim"], h.get("id", 0))
    )[:head_n]
    head_meta: dict[int, tuple[float, int]] = {}
    prev_eff = float("inf")
    for idx, hm in enumerate(head_mems):
        eff = min(hm["sim"], prev_eff)
        head_meta[id(hm)] = (eff, idx)
        prev_eff = eff
    head_floor = prev_eff

    def _key(h: dict):
        if h.get("source") != "memories":
            return (-h["sim"], 0, 0, -h["sim"])
        hm = head_meta.get(id(h))
        if hm is not None:
            return (-hm[0], 0, hm[1], -h["sim"])
        return (-min(h["sim"], head_floor), 1, 0, -h["sim"])

    return sorted(hits, key=_key)


def _noise_band(
    conn: sqlite3.Connection,
    sources: tuple[str, ...],
    caller: str | None,
    caller_namespace: str | None,
    namespace: str | None,
    include_private: bool,
    embedder: emb_mod.Embedder,
) -> tuple[float, float]:
    try:
        db_id = next(
            (r[2] for r in conn.execute("PRAGMA database_list").fetchall() if r[1] == "main"),
            "",
        )
    except sqlite3.Error:
        db_id = ""
    # Do not cache in-memory databases across unrelated connections
    cacheable = bool(db_id)
    key = (
        db_id,
        embedder.model_id,
        db.norm_id(caller),
        db.norm_id(caller_namespace),
        db.norm_id(namespace),
        sources,
        bool(include_private),
    )
    now = time.time()
    if cacheable:
        cached = _BAND_CACHE.get(key)
        if cached is not None and now - cached[0] < _BAND_TTL:
            return cached[1]

    tops: list[float] = []
    had_err = False
    for probe in CALIBRATION_PROBES:
        qvec = embedder.embed_one(probe)
        best = 0.0
        for src in sources:
            if src == "memories":
                hits, _, err, _, _, _ = _fetch_memories(
                    conn, qvec, caller, caller_namespace, namespace, include_private, embedder
                )
            elif src == "procedures":
                hits, _, err, _, _, _ = _fetch_procedures(conn, qvec, namespace)
            else:
                continue
            if err:
                had_err = True
            if hits:
                best = max(best, max(h["sim"] for h in hits))
        tops.append(best)

    band = (sum(tops) / len(tops), max(tops)) if tops else (0.0, 0.0)
    if cacheable and not had_err:
        if len(_BAND_CACHE) >= _BAND_MAX:
            _BAND_CACHE.clear()
        _BAND_CACHE[key] = (now, band)
    return band


def recall(
    conn: sqlite3.Connection,
    query: str,
    caller: str | None = None,
    caller_namespace: str | None = None,
    k: int = 10,
    reach: str = "all",
    sources: list[str] | tuple[str, ...] | None = None,
    namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
    min_sim: float | None = None,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Multi-corpus raw-similarity recall calibrated against per-scope nonsense probes."""
    if sources is None:
        if reach not in REACHES:
            return {
                "ok": False,
                "error": f"Unknown reach {reach!r}; valid reaches: {sorted(REACHES)}",
            }
        src_tuple = REACHES[reach]
    else:
        src_tuple = tuple(sources)

    emb = embedder or emb_mod.get_embedder()
    qvec = emb.embed_one(query)
    t0 = time.time()

    all_hits: list[dict] = []
    eligible: dict[str, int] = {}
    coverage: dict[str, str] = {}
    screened_cred: dict[str, int] = {}
    screened_empty: dict[str, int] = {}
    errors: list[str] = []
    superseded_left: list[tuple[float, float]] = []

    for src in src_tuple:
        if src == "memories":
            hits, n, err, sc, se, cov = _fetch_memories(
                conn, qvec, caller, caller_namespace, namespace, include_private, emb
            )
            if hits and not include_superseded:
                hits, left = _current_in_place(
                    conn, hits, caller, caller_namespace, include_private, qvec
                )
                superseded_left.extend(left)
        elif src == "procedures":
            hits, n, err, sc, se, cov = _fetch_procedures(conn, qvec, namespace)
        else:
            errors.append(f"{src}: unknown source")
            continue

        eligible[src] = n
        if cov:
            coverage[src] = cov
        if sc:
            screened_cred[src] = sc
        if se:
            screened_empty[src] = se
        if err:
            errors.append(err)
        all_hits.extend(hits)

    all_hits.sort(key=lambda h: -h["sim"])
    noise_mean, noise_max = _noise_band(
        conn, src_tuple, caller, caller_namespace, namespace, include_private, emb
    )
    s_thresh = strong_threshold(noise_mean, noise_max)

    ranked = all_hits if min_sim is None else [h for h in all_hits if h["sim"] >= float(min_sim)]
    ranked = _rank_with_memory_head(ranked)
    rank_pos = {id(h): idx for idx, h in enumerate(ranked)}

    # Per-source cap so a huge corpus cannot crowd out a smaller one
    best_of: dict[str, dict] = {}
    for h in ranked:
        best_of.setdefault(h["source"], h)
    live = len(best_of)
    cap = -(-int(k) // live) if live else int(k)
    mem_cap = (
        min(int(k), max(cap, search_mod.MMR_HEAD_SLOTS + 1))
        if search_mod.MMR_HEAD_SLOTS > 0
        else cap
    )

    picked = sorted(best_of.values(), key=lambda h: rank_pos[id(h)])[: int(k)]
    by_src_taken: dict[str, int] = {h["source"]: 1 for h in picked}
    seated = {id(h) for h in picked}
    deferred: list[dict] = []

    for h in ranked:
        if len(picked) >= int(k):
            break
        if id(h) in seated:
            continue
        src = h["source"]
        src_cap = mem_cap if src == "memories" else cap
        if by_src_taken.get(src, 0) < src_cap:
            picked.append(h)
            by_src_taken[src] = by_src_taken.get(src, 0) + 1
        else:
            deferred.append(h)

    spilled = 0
    if len(picked) < int(k):
        spill = deferred[: int(k) - len(picked)]
        spilled = len(spill)
        picked.extend(spill)

    strong = sorted(picked, key=lambda h: rank_pos[id(h)])

    # Settle supersession stand-in counts on returned memory hits
    sup_stood = 0
    sup_left_out = 0
    mem_hits = [h for h in strong if h["source"] == "memories"]
    if superseded_left and strong:
        cut = min(h["sim"] for h in (mem_hits or strong))
        sup_left_out = sum(1 for s, _rs in superseded_left if s >= cut)
        for h in strong:
            st = h.pop("_stood", None)
            if st:
                cnt = sum(1 for s, _rs in st if s >= cut)
                if cnt:
                    h["stands_for_superseded"] = cnt
                    sup_stood += 1
    for h in all_hits:
        h.pop("_stood", None)
        h.pop("_row_sim", None)

    kept_ids = {id(h) for h in picked}
    dropped = [h["sim"] for h in ranked if id(h) not in kept_ids]
    inversion = (
        max(dropped) - min(h["sim"] for h in picked)
        if dropped and picked and max(dropped) > min(h["sim"] for h in picked)
        else 0.0
    )

    for h in strong:
        c = h.pop("content", "") or ""
        h["content_chars"] = len(c)
        h["snippet"] = (
            c[:280] + f"… [truncated, {len(c)} chars total]" if len(c) > 280 else c
        )
        if not h.get("title"):
            h["title"] = f"{h['source']}#{h['id']}"
        h["sim"] = round(float(h["sim"]), 4)
        if h.get("own_sim") is not None:
            h["own_sim"] = round(float(h["own_sim"]), 4)
        h["band"] = classify_band(h["sim"], noise_mean, noise_max)

    # Attach 1-hop associative links onto memory hits
    links.attach_links(
        conn,
        strong,
        caller=caller,
        caller_namespace=caller_namespace,
        current_only=not include_superseded,
        include_private=include_private,
        query_vec=qvec,
        embedder=emb,
    )

    # Check unindexed vs declined_by_design in memories scope
    unindexed_block = None
    if "memories" in src_tuple:
        u_sql = (
            "SELECT m.title, m.tags, m.content FROM memories m "
            "LEFT JOIN memory_embeddings e ON e.entry_id = m.id "
            "WHERE e.entry_id IS NULL" + db.live_clause("m")
        )
        u_params: list = []
        if namespace and db.norm_id(namespace) != "all":
            u_sql += " AND LOWER(m.namespace) = ?"
            u_params.append(db.norm_id(namespace))
        u_rows = conn.execute(u_sql, u_params).fetchall()
        miss_n = sum(1 for t, tg, c in u_rows if emb_mod.is_indexable(t, tg, c))
        declined_n = len(u_rows) - miss_n
        if miss_n or declined_n:
            unindexed_block = {
                "memories": miss_n,
                "declined_by_design": declined_n,
                "namespace": namespace or "all",
            }

    searched: dict = {
        "sources": list(src_tuple),
        "eligible": eligible,
        "coverage": coverage,
        "total_eligible": sum(eligible.values()),
        "considered": len(ranked),
        "returned": len(strong),
        "per_source_cap": cap,
        "sources_with_candidates": live,
        "spilled_past_cap": spilled,
        "rank_inversion": round(float(inversion), 4),
        "cutoff_sim": round(min(h["sim"] for h in strong), 4) if strong else None,
        "min_sim": min_sim,
        "noise_band": {
            "mean_top1": round(noise_mean, 4),
            "max_top1": round(noise_max, 4),
            "strong_above": round(s_thresh, 4),
            "probes": len(CALIBRATION_PROBES),
        },
        "complete": not bool(errors),
        "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
    }
    if screened_cred:
        searched["screened_credentials"] = screened_cred
    if screened_empty:
        searched["screened_empty"] = screened_empty
    if unindexed_block:
        searched["unindexed"] = unindexed_block
    if sup_left_out or sup_stood:
        searched["superseded_left_out"] = sup_left_out
        searched["superseded_stood_in"] = sup_stood
        searched["superseded_note"] = search_mod.superseded_note(sup_left_out, sup_stood)
    if errors:
        searched["errors"] = errors

    out: dict = {
        "ok": True,
        "reach": reach,
        "searched": searched,
        "count": len(strong),
        "hits": strong,
    }
    if strong and all(h["band"] in ("weak", "none") for h in strong):
        out["all_in_noise"] = True
        out["message"] = (
            f"All hits sit at or below this scope's nonsense probe ceiling ({noise_max:.4f}). "
            "The store may hold no relevant answer to this query."
        )
    if not strong:
        out["miss"] = True
        if min_sim is not None and all_hits:
            out["message"] = (
                f"{len(all_hits)} candidate(s) were in scope but none cleared min_sim={min_sim} "
                f"(highest was {all_hits[0]['sim']:.4f}; nonsense ceiling is {noise_max:.4f})."
            )
        elif sum(eligible.values()) == 0:
            out["message"] = (
                "No indexed rows were in scope across the requested sources. "
                "Check caller/namespace scope or run indexing."
            )
        else:
            out["message"] = "Eligible rows existed but produced no hits; inspect searched.errors."
    return out
