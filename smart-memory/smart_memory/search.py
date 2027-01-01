"""Shannon surprise-weighted MMR retrieval over memories.

Features:
- Vectorized O(target * n) Maximal Marginal Relevance (default lambda=0.8)
- 2-slot whole-row similarity head guarantee (MMR_HEAD_SLOTS = 2) so a finding
  and its correction remain adjacent without diversity penalty
- Chunk-level best-vector scoring for long memories in the tail
- Budget-cap enforcement: min(k, budget_rows) with MMR_HEAD_SLOTS floor
- Non-destructive supersession stand-in (superseded rows drop out by default and
  their chain tip ranks in their place with `stands_for_superseded`)
- Serve-time credential and <5 alphanumeric suppression
"""

from __future__ import annotations

import sqlite3
from typing import Iterable

from smart_memory import db, embedder as emb_mod, links

MMR_HEAD_SLOTS = 2
EXCERPT_CHARS = 280


def _page_size(
    n: int,
    k: int,
    budget_chars: int | None,
    snippet_chars: int,
    index_only: bool,
) -> int:
    """Compute how many rows to select: min(k, budget_rows), floored at MMR_HEAD_SLOTS."""
    if n <= 0:
        return 0
    if budget_chars is not None and budget_chars > 0:
        per_row = 140 + (snippet_chars if index_only else EXCERPT_CHARS)
        budget_rows = max(MMR_HEAD_SLOTS, budget_chars // max(per_row, 1))
        cap = min(budget_rows, k) if k and k > 0 else budget_rows
        return min(n, max(MMR_HEAD_SLOTS, cap))
    return min(n, max(1, int(k))) if k and k > 0 else n


def _mmr_page(
    doc_vecs: list,
    sim_to_query: list[float],
    row_sim: list[float],
    target: int,
    lambda_: float,
) -> list[int]:
    """Select `target` indices: MMR_HEAD_SLOTS by raw whole-row sim, then O(target*n) MMR."""
    n = len(sim_to_query)
    if n == 0 or target <= 0:
        return []
    target = min(target, n)
    head = min(MMR_HEAD_SLOTS, target)

    selected_idx: list[int] = sorted(range(n), key=lambda i: (-row_sim[i], i))[:head]
    selected_set: set[int] = set(selected_idx)

    max_sim_to_sel = [float("-inf")] * n
    for j in selected_idx:
        dots = emb_mod.batch_dots(doc_vecs, doc_vecs[j])
        for i in range(n):
            if dots[i] > max_sim_to_sel[i]:
                max_sim_to_sel[i] = dots[i]

    while len(selected_idx) < target:
        best_i = -1
        best_score = float("-inf")
        for i in range(n):
            if i in selected_set:
                continue
            penalty = 0.0 if max_sim_to_sel[i] == float("-inf") else max_sim_to_sel[i]
            score = lambda_ * sim_to_query[i] - (1.0 - lambda_) * penalty
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        selected_idx.append(best_i)
        selected_set.add(best_i)
        dots = emb_mod.batch_dots(doc_vecs, doc_vecs[best_i])
        for i in range(n):
            if dots[i] > max_sim_to_sel[i]:
                max_sim_to_sel[i] = dots[i]

    return selected_idx


def superseded_note(left_out: int, stood: int) -> str:
    return (
        f"{left_out} superseded memor{'y' if left_out == 1 else 'ies'} that would have ranked here "
        f"left out; {stood} current row{'' if stood == 1 else 's'} stand{'s' if stood == 1 else ''} "
        "in a superseded row's place (stands_for_superseded). Use memory_query(ids=...) to inspect "
        "historical rows or pass include_superseded=True."
    )


def surprise_weighted_search(
    conn: sqlite3.Connection,
    query: str,
    namespace: str | None = None,
    k: int = 10,
    exclude_ids: Iterable[int] | None = None,
    lambda_: float = 0.8,
    min_content_chars: int = 80,
    index_only: bool = False,
    snippet_chars: int = 0,
    budget_chars: int | None = None,
    decay: bool = False,
    full: bool = False,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
    embedder: emb_mod.Embedder | None = None,
) -> dict:
    """Surprise-weighted MMR search over indexed memories."""
    emb = embedder or emb_mod.get_embedder()
    exclude_set = {int(i) for i in (exclude_ids or [])}
    query_vec = emb.embed_one(query)
    expected_bytes = emb_mod.vec_dim(query_vec) * 4

    sql = (
        "SELECT m.id, m.namespace, m.author, m.title, m.content, m.tags, "
        "       m.created_at, m.session_date, m.visibility, m.mem_type, "
        "       e.embedding, m.superseded_by, m.proposed_superseded_by, "
        "       m.unresolved, m.decayed_weight, m.importance, m.untrusted_ctx "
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

    rows = conn.execute(sql, params).fetchall()

    candidates: list[dict] = []
    doc_vecs: list = []
    screened_credentials = 0
    screened_empty = 0

    for r in rows:
        rid = int(r["id"])
        if rid in exclude_set:
            continue
        blob = r["embedding"]
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != expected_bytes:
            continue
        title = r["title"] or ""
        content = r["content"] or ""
        tags = r["tags"] or ""
        if emb_mod.is_credential_row(tags, content):
            screened_credentials += 1
            continue
        if not emb_mod.has_content(f"{title} {content}"):
            screened_empty += 1
            continue
        if len(content) < int(min_content_chars):
            continue
        candidates.append(
            {
                "id": rid,
                "namespace": r["namespace"],
                "author": r["author"],
                "title": title,
                "content": content,
                "tags": tags,
                "created_at": r["created_at"],
                "session_date": r["session_date"],
                "visibility": r["visibility"],
                "mem_type": r["mem_type"],
                "superseded_by": r["superseded_by"],
                "proposed_superseded_by": r["proposed_superseded_by"],
                "unresolved": r["unresolved"],
                "decayed_weight": r["decayed_weight"],
                "importance": r["importance"],
                "untrusted_ctx": r["untrusted_ctx"],
            }
        )
        doc_vecs.append(emb_mod.decode_blob(blob))

    if not candidates:
        out: dict = {
            "count": 0,
            "memories": [],
            "supersession_checked": True,
        }
        if screened_credentials:
            out["screened_credentials"] = screened_credentials
        if screened_empty:
            out["screened_empty"] = screened_empty
        return out

    sim_to_query = emb_mod.batch_dots(doc_vecs, query_vec)
    # Whole-row similarity governs the 2 head slots so a long neighbor's late chunk
    # cannot displace a correction in the head.
    row_sim = list(sim_to_query)

    chunk_best = emb_mod.chunk_max_sims(
        conn, query_vec, entry_ids=[m["id"] for m in candidates], model_id=emb.model_id
    )
    if chunk_best:
        for i, m in enumerate(candidates):
            cs = chunk_best.get(m["id"])
            if cs is not None and cs > sim_to_query[i]:
                sim_to_query[i] = cs

    raw_sim = list(sim_to_query)

    decay_source = None
    if decay:
        swept = 0
        for i, m in enumerate(candidates):
            if m.get("unresolved"):
                continue
            w = m.get("decayed_weight")
            if w is None:
                continue
            base = max(1.0, float(m.get("importance") or 3))
            factor = max(0.0, min(1.0, float(w) / base))
            sim_to_query[i] *= factor
            row_sim[i] *= factor
            swept += 1
        if swept:
            decay_source = "stored"

    stands_for: dict[int, list[int]] = {}
    pool0 = None
    n0 = len(candidates)

    if not include_superseded and any(m["superseded_by"] is not None for m in candidates):
        tip_of = db.ChainTips(conn)
        pool0 = (
            list(doc_vecs),
            list(sim_to_query),
            list(row_sim),
            {i for i, m in enumerate(candidates) if m["superseded_by"] is not None},
        )
        pos = {m["id"]: i for i, m in enumerate(candidates) if m["superseded_by"] is None}
        svs, svp = db.stand_in_clause("m", caller, caller_namespace, include_private=include_private)
        ns_req = db.norm_id(namespace)

        for i in range(n0):
            m = candidates[i]
            if m["superseded_by"] is None:
                continue
            tid = tip_of(m["id"])
            if tid is None or tid in exclude_set:
                continue
            j = pos.get(tid)
            if j is None:
                r = conn.execute(
                    "SELECT m.id, m.namespace, m.author, m.title, m.content, m.tags, "
                    "       m.created_at, m.session_date, m.visibility, m.mem_type, "
                    "       e.embedding, m.superseded_by, m.proposed_superseded_by, "
                    "       m.unresolved, m.decayed_weight, m.importance, m.untrusted_ctx "
                    "FROM memories m JOIN memory_embeddings e ON e.entry_id = m.id "
                    f"WHERE m.id = ?{svs}",
                    [tid] + svp,
                ).fetchone()
                if r is None:
                    continue
                if emb_mod.is_credential_row(r["tags"] or "", r["content"] or ""):
                    continue
                blob = r["embedding"]
                if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != expected_bytes:
                    continue
                tvec = emb_mod.decode_blob(blob)
                own = emb_mod.dot_vec(tvec, query_vec)
                row_ns = db.norm_id(r["namespace"])
                in_ns = not ns_req or ns_req == "all" or row_ns == ns_req
                if in_ns:
                    own_ranked = own
                    if decay and not r["unresolved"] and r["decayed_weight"] is not None:
                        base = max(1.0, float(r["importance"] or 3))
                        own_ranked = own * max(0.0, min(1.0, float(r["decayed_weight"]) / base))
                    eff_s = max(own_ranked, sim_to_query[i])
                    eff_rs = max(own_ranked, row_sim[i])
                else:
                    eff_s = sim_to_query[i]
                    eff_rs = row_sim[i]
                candidates.append(
                    {
                        "id": int(r["id"]),
                        "namespace": r["namespace"],
                        "author": r["author"],
                        "title": r["title"] or "",
                        "content": r["content"] or "",
                        "tags": r["tags"] or "",
                        "created_at": r["created_at"],
                        "session_date": r["session_date"],
                        "visibility": r["visibility"],
                        "mem_type": r["mem_type"],
                        "superseded_by": None,
                        "proposed_superseded_by": r["proposed_superseded_by"],
                        "unresolved": r["unresolved"],
                        "decayed_weight": r["decayed_weight"],
                        "importance": r["importance"],
                        "untrusted_ctx": r["untrusted_ctx"],
                    }
                )
                doc_vecs.append(tvec)
                sim_to_query.append(eff_s)
                row_sim.append(eff_rs)
                raw_sim.append(own)
                j = pos[tid] = len(candidates) - 1
            else:
                if sim_to_query[i] > sim_to_query[j]:
                    sim_to_query[j] = sim_to_query[i]
                if row_sim[i] > row_sim[j]:
                    row_sim[j] = row_sim[i]
            stands_for.setdefault(candidates[j]["id"], []).append(i)

        keep = [i for i, m in enumerate(candidates) if m["superseded_by"] is None]
        candidates = [candidates[i] for i in keep]
        doc_vecs = [doc_vecs[i] for i in keep]
        sim_to_query = [sim_to_query[i] for i in keep]
        row_sim = [row_sim[i] for i in keep]
        raw_sim = [raw_sim[i] for i in keep]

    if not candidates:
        left_n = 0
        if pool0 is not None:
            p0_target = _page_size(n0, k, budget_chars, snippet_chars, index_only)
            p0_page = set(_mmr_page(pool0[0], pool0[1], pool0[2], p0_target, lambda_))
            left_n = len(p0_page & pool0[3])
        out = {"count": 0, "memories": [], "supersession_checked": True}
        if left_n:
            out["superseded_left_out"] = left_n
            out["superseded_note"] = superseded_note(left_n, 0)
        return out

    target = _page_size(len(candidates), k, budget_chars, snippet_chars, index_only)
    selected_idx = _mmr_page(doc_vecs, sim_to_query, row_sim, target, lambda_)

    results: list[dict] = []
    n_superseded = 0
    for i in selected_idx:
        m = candidates[i]
        if index_only:
            item: dict = {
                "id": m["id"],
                "namespace": m["namespace"],
                "author": m["author"],
                "title": m["title"],
                "created_at": m["created_at"],
                "session_date": m["session_date"],
                "visibility": m["visibility"],
                "mem_type": m["mem_type"],
                "content_chars": len(m["content"]),
                "superseded_by": m["superseded_by"],
                "unresolved": m["unresolved"],
                "sim_to_query": round(float(raw_sim[i]), 4),
                "ranking_score": round(float(sim_to_query[i]), 4),
                "decayed_weight": m["decayed_weight"],
                "importance": m["importance"],
            }
            if snippet_chars > 0:
                item["snippet"] = m["content"][:snippet_chars]
        else:
            item = {
                "id": m["id"],
                "namespace": m["namespace"],
                "author": m["author"],
                "title": m["title"],
                "tags": m["tags"],
                "created_at": m["created_at"],
                "session_date": m["session_date"],
                "visibility": m["visibility"],
                "mem_type": m["mem_type"],
                "importance": m["importance"],
                "sim_to_query": round(float(raw_sim[i]), 4),
                "ranking_score": round(float(sim_to_query[i]), 4),
            }
            content = m["content"]
            item["content_chars"] = len(content)
            if full or len(content) <= EXCERPT_CHARS:
                item["content"] = content
            else:
                item["snippet"] = content[:EXCERPT_CHARS] + f"… [truncated, {len(content)} chars total]"
            if m.get("unresolved"):
                item["unresolved"] = m["unresolved"]
            if m.get("untrusted_ctx"):
                item["untrusted_ctx"] = m["untrusted_ctx"]

        if m.get("superseded_by") is not None:
            chain = db.walk_supersession(conn, m["id"])
            if chain:
                n_superseded += 1
                item["SUPERSEDED"] = True
                item["corrected_by"] = chain
                item["current_truth_id"] = chain[-1]["id"]
        elif m.get("proposed_superseded_by") is not None:
            item["PROPOSED_CORRECTION"] = m["proposed_superseded_by"]

        stood_n = len(stands_for.get(m["id"], ()))
        if stood_n:
            item["stands_for_superseded"] = stood_n
        results.append(item)

    links_err = links.attach_links(
        conn,
        results,
        caller=caller,
        caller_namespace=caller_namespace,
        current_only=not include_superseded,
        include_private=include_private,
        query_vec=query_vec,
        embedder=emb,
    )

    left_n = 0
    if pool0 is not None:
        p0_target = _page_size(n0, k, budget_chars, snippet_chars, index_only)
        p0_page = set(_mmr_page(pool0[0], pool0[1], pool0[2], p0_target, lambda_))
        left_n = len(p0_page & pool0[3])
    stood_rows = sum(1 for d in results if d.get("stands_for_superseded"))

    payload: dict = {
        "count": len(results),
        "memories": results,
        "supersession_checked": True,
    }
    if decay_source:
        payload["decay_source"] = decay_source
    if n_superseded:
        payload["superseded_in_results"] = n_superseded
    if left_n or stood_rows:
        payload["superseded_left_out"] = left_n
        payload["superseded_stood_in"] = stood_rows
        payload["superseded_note"] = superseded_note(left_n, stood_rows)
    if screened_credentials:
        payload["screened_credentials"] = screened_credentials
    if screened_empty:
        payload["screened_empty"] = screened_empty
    if links_err:
        payload["links_unavailable"] = links_err
    return payload
