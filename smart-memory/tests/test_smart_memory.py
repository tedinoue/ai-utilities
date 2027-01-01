"""Comprehensive offline test suite for smart-memory.

Uses temporary SQLite databases and deterministic HashEmbedder so all tests run
offline in under 3 seconds with zero network or model weight downloads.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path

import smart_memory
from smart_memory import (
    CredentialGuard,
    HashEmbedder,
    db,
    embedder as emb_mod,
    links,
    procedures,
    recall as recall_mod,
    search as search_mod,
    server,
    store,
)


class SmartMemoryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "test_smart.db")
        self.embedder = HashEmbedder(dim=384)
        emb_mod.set_embedder(self.embedder)
        emb_mod.set_credential_guard(CredentialGuard())
        recall_mod.clear_band_cache()
        self.conn = db.get_db(self.db_path)
        db.init_db(self.conn)
        server.configure(db_path=self.db_path, embedder_backend="hash")

    def tearDown(self) -> None:
        self.conn.close()
        emb_mod.reset_embedder()
        recall_mod.clear_band_cache()
        self._tmp.cleanup()

    def test_package_resolves_inside_repo(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        pkg_path = Path(smart_memory.__file__).resolve()
        self.assertTrue(
            str(pkg_path).startswith(str(repo_root)),
            f"smart_memory.__file__ ({pkg_path}) must resolve inside {repo_root}",
        )

    # ---- 1. Save, query (FTS5 + partial fallback + IDs), recent, dedupe fold/unfold ----

    def test_save_query_recent_and_dedupe(self) -> None:
        r1 = store.memory_save(
            self.conn,
            title="Database WAL checkpoint tuning",
            content="Configure SQLite WAL journal mode with 30-second busy timeout so concurrent MCP workers do not fail on write locks.",
            author="agent-a",
            namespace="engineering",
            tags="sqlite, wal, concurrency",
            importance=4,
            visibility="namespace",
            embedder=self.embedder,
        )
        self.assertTrue(r1["success"])
        self.assertTrue(r1["embedded"])

        r2 = store.memory_save(
            self.conn,
            title="Database WAL checkpoint duplicate note",
            content="Configure SQLite WAL journal mode with 30-second busy timeout so concurrent MCP workers do not fail on write locks during bursts.",
            author="agent-a",
            namespace="engineering",
            tags="sqlite, wal",
            importance=3,
            visibility="namespace",
            embedder=self.embedder,
        )
        self.assertTrue(r2["success"])
        self.assertIn("check_these", r2)
        self.assertEqual(r2["check_these"][0]["id"], r1["id"])

        # FTS5 query finds both
        q = store.memory_query(
            self.conn,
            search="SQLite WAL busy timeout",
            caller="agent-a",
            caller_namespace="engineering",
        )
        self.assertEqual(q["count"], 2)

        # Partial-match fallback when one term does not exist
        qp = store.memory_query(
            self.conn,
            search="SQLite nonexistenttermxyz",
            caller="agent-a",
            caller_namespace="engineering",
        )
        self.assertGreaterEqual(qp["count"], 1)
        self.assertTrue(qp.get("partial_match"))

        # Recent returns newest first
        rec = store.memory_recent(
            self.conn, n=2, caller="agent-a", caller_namespace="engineering"
        )
        self.assertEqual([m["id"] for m in rec["memories"]], [r2["id"], r1["id"]])

        # Fold duplicate r2 into r1 -> r2 disappears from similarity/FTS search, listed under folded_duplicates on r1
        fold = store.memory_fold(
            self.conn,
            duplicate_id=r2["id"],
            held_id=r1["id"],
            actor="agent-a",
            reason="near-duplicate WAL note",
        )
        self.assertTrue(fold["ok"])
        q_after = store.memory_query(
            self.conn,
            search="SQLite WAL busy timeout",
            caller="agent-a",
            caller_namespace="engineering",
        )
        self.assertEqual([m["id"] for m in q_after["memories"]], [r1["id"]])
        self.assertEqual(q_after["memories"][0]["folded_duplicates"], [r2["id"]])

        # Unfold restores r2 and blocks re-folding the same pair
        unfold = store.memory_unfold(
            self.conn, memory_id=r2["id"], actor="agent-a", reason="distinct burst detail"
        )
        self.assertTrue(unfold["ok"])
        refold = store.memory_fold(
            self.conn,
            duplicate_id=r2["id"],
            held_id=r1["id"],
            actor="agent-a",
            reason="retry fold",
        )
        self.assertFalse(refold["ok"])
        self.assertEqual(refold["error"], "overridden")

    # ---- 2. Credential & <5 alnum contentless suppression (index-time + serve-time) ----

    def test_credential_and_contentless_suppression(self) -> None:
        # Credential by secret pattern
        c1 = store.memory_save(
            self.conn,
            title="Production deployment token",
            content="Use " + "ghp_" + "1234567890abcdefghijklmnopqrstuv for the release bot credential store.",
            author="ops",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        self.assertTrue(c1["success"])
        self.assertFalse(c1["embedded"])
        self.assertIn("embed_declined", c1)

        # Credential by tag (explicit credential tag, while ordinary 'tokenizers' prose is allowed!)
        c2 = store.memory_save(
            self.conn,
            title="Service vault entry",
            content="Stored rotation notes for the internal signing key vault and backup workflow.",
            author="ops",
            namespace="engineering",
            tags="api-key, vault",
            visibility="public",
            embedder=self.embedder,
        )
        self.assertFalse(c2["embedded"])

        # Ordinary note about tokenizers / token budgets MUST NOT be suppressed
        ok_tok = store.memory_save(
            self.conn,
            title="Context token budget strategy",
            content="Keep prompt token budgets under 8000 tokens by returning concise 280-character excerpts during retrieval and expanding by ID on demand.",
            author="ops",
            namespace="engineering",
            tags="tokenizer, token-budget",
            visibility="public",
            embedder=self.embedder,
        )
        self.assertTrue(ok_tok["embedded"])

        # Contentless (<5 alnum) declined at index time
        stub = store.memory_save(
            self.conn,
            title="---",
            content="!!! ... ???",
            author="ops",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        self.assertTrue(stub["success"])
        self.assertFalse(stub["embedded"])

        # Direct ID lookup STILL opens credential row transparently
        direct = store.memory_query(self.conn, ids=[c1["id"]])
        self.assertEqual(direct["count"], 1)
        self.assertIn("ghp_", direct["memories"][0]["content"])

        # Serve-time guard: even if an embedding was manually injected for a credential & stub,
        # both surprise_weighted_search and recall suppress them and report screened counts.
        fake_blob = emb_mod.encode_blob(self.embedder.embed_one("deployment token credential vault"))
        self.conn.execute(
            "INSERT OR REPLACE INTO memory_embeddings (entry_id, embedding, model_id) VALUES (?, ?, ?)",
            (c1["id"], fake_blob, self.embedder.model_id),
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO memory_embeddings (entry_id, embedding, model_id) VALUES (?, ?, ?)",
            (stub["id"], fake_blob, self.embedder.model_id),
        )
        self.conn.commit()

        s_res = search_mod.surprise_weighted_search(
            self.conn,
            query="deployment token credential",
            min_content_chars=0,
            caller="ops",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        returned_ids = {m["id"] for m in s_res["memories"]}
        self.assertNotIn(c1["id"], returned_ids)
        self.assertNotIn(stub["id"], returned_ids)
        self.assertEqual(s_res.get("screened_credentials"), 1)
        self.assertEqual(s_res.get("screened_empty"), 1)

        rec_res = recall_mod.recall(
            self.conn,
            query="deployment token credential",
            reach="memories",
            caller="ops",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        rec_ids = {h["id"] for h in rec_res["hits"]}
        self.assertNotIn(c1["id"], rec_ids)
        self.assertNotIn(stub["id"], rec_ids)
        self.assertEqual(rec_res["searched"].get("screened_credentials", {}).get("memories"), 1)
        self.assertEqual(rec_res["searched"].get("screened_empty", {}).get("memories"), 1)

    # ---- 3. Non-destructive supersession stand-in, unsupersede, retire/unretire, rewrite/restore ----

    def test_supersession_standin_unsupersede_and_retire_restore(self) -> None:
        old = store.memory_save(
            self.conn,
            title="Cache TTL policy for gateway responses",
            content="Gateway response cache uses a 60-second TTL across all inference endpoints to balance latency and staleness.",
            author="alice",
            namespace="engineering",
            session_date="2026-01-10",
            visibility="public",
            embedder=self.embedder,
        )
        new = store.memory_save(
            self.conn,
            title=f"Updated cache policy replacing #{old['id']}",
            content=f"Supersedes #{old['id']}: gateway response caching was switched to a 300-second TTL with explicit invalidation hooks on deploy.",
            author="alice",
            namespace="engineering",
            session_date="2026-02-15",
            visibility="public",
            embedder=self.embedder,
        )

        # Empty reason refused
        bad = store.memory_supersede(self.conn, old["id"], new["id"], actor="alice", reason="   ")
        self.assertFalse(bad["ok"])

        # Machine mark succeeds directly because new explicitly cites #<old_id>
        sup = store.memory_supersede(
            self.conn,
            stale_id=old["id"],
            superseded_by=new["id"],
            actor="sync-bot",
            reason="explicit correction reference",
            machine=True,
        )
        self.assertTrue(sup["ok"])
        self.assertTrue(sup["earned_direct_write"])
        self.assertEqual(sup["superseded_by"], new["id"])

        # Default surprise search drops stale row and stands in current truth
        sr = search_mod.surprise_weighted_search(
            self.conn,
            query="60-second TTL gateway response cache",
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        ids = [m["id"] for m in sr["memories"]]
        self.assertNotIn(old["id"], ids)
        self.assertIn(new["id"], ids)
        stand_in = next(m for m in sr["memories"] if m["id"] == new["id"])
        self.assertEqual(stand_in.get("stands_for_superseded"), 1)

        # include_superseded=True shows old row marked with full correction chain
        sr_inc = search_mod.surprise_weighted_search(
            self.conn,
            query="60-second TTL gateway response cache",
            caller="alice",
            caller_namespace="engineering",
            include_superseded=True,
            embedder=self.embedder,
        )
        old_hit = next(m for m in sr_inc["memories"] if m["id"] == old["id"])
        self.assertTrue(old_hit["SUPERSEDED"])
        self.assertEqual(old_hit["current_truth_id"], new["id"])

        # Direct ID lookup always reads old row with chain
        id_hit = store.memory_query(self.conn, ids=[old["id"]])
        self.assertEqual(id_hit["count"], 1)
        self.assertEqual(id_hit["memories"][0]["current_truth_id"], new["id"])

        # Unsupersede restores old row to default search
        unsup = store.memory_unsupersede(
            self.conn, memory_id=old["id"], actor="alice", reason="re-evaluating 60s tier"
        )
        self.assertTrue(unsup["ok"])
        sr_after = search_mod.surprise_weighted_search(
            self.conn,
            query="60-second TTL gateway response cache",
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertIn(old["id"], [m["id"] for m in sr_after["memories"]])

        # Retire hides row from default search while keeping it openable by ID; unretire brings it back
        ret = store.memory_retire(
            self.conn, memory_id=old["id"], actor="alice", reason="archived legacy policy"
        )
        self.assertTrue(ret["ok"])
        sr_ret = search_mod.surprise_weighted_search(
            self.conn,
            query="60-second TTL gateway response cache",
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertNotIn(old["id"], [m["id"] for m in sr_ret["memories"]])
        self.assertEqual(store.memory_query(self.conn, ids=[old["id"]])["count"], 1)

        unret = store.memory_unretire(
            self.conn, memory_id=old["id"], actor="alice", reason="needed for audit"
        )
        self.assertTrue(unret["ok"])
        sr_unret = search_mod.surprise_weighted_search(
            self.conn,
            query="60-second TTL gateway response cache",
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertIn(old["id"], [m["id"] for m in sr_unret["memories"]])

        # Rewrite archives previous version and memory_restore brings it back byte-exact
        orig_content = store.memory_query(self.conn, ids=[new["id"]])["memories"][0]["content"]
        rw = store.memory_rewrite(
            self.conn,
            memory_id=new["id"],
            title="Concise cache policy",
            content="Gateway cache uses 300-second TTL with deploy-time invalidation across every edge region and cluster node.",
            mem_type="semantic",
            actor="alice",
            reason="tighten wording",
            embedder=self.embedder,
        )
        self.assertTrue(rw["ok"])
        restored = store.memory_restore(
            self.conn,
            memory_id=new["id"],
            history_id=rw["history_id"],
            actor="alice",
            embedder=self.embedder,
        )
        self.assertTrue(restored["ok"])
        after_restore = store.memory_query(self.conn, ids=[new["id"]])["memories"][0]["content"]
        self.assertEqual(after_restore, orig_content)

    # ---- 4. 3-tier courtesy visibility rules ----

    def test_three_tier_courtesy_visibility(self) -> None:
        pub = store.memory_save(
            self.conn,
            title="Public style convention",
            content="All repositories use MIT licensing and keep architecture whitepapers alongside README files for portability.",
            author="alice",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        ns_only = store.memory_save(
            self.conn,
            title="Engineering namespace staging note",
            content="Engineering staging cluster rotates TLS certificates every Tuesday morning during the maintenance window.",
            author="alice",
            namespace="engineering",
            visibility="namespace",
            embedder=self.embedder,
        )
        priv = store.memory_save(
            self.conn,
            title="Alice private draft scratchpad",
            content="Personal draft outline for refactoring the scheduler lock queue before proposing it to the engineering team.",
            author="alice",
            namespace="engineering",
            visibility="private",
            embedder=self.embedder,
        )

        # Outsider in research namespace sees public only
        out_res = store.memory_query(self.conn, caller="carol", caller_namespace="research")
        out_ids = {m["id"] for m in out_res["memories"]}
        self.assertEqual(out_ids, {pub["id"]})

        # Teammate Bob in engineering sees public + namespace, NOT Alice's private row
        bob_res = store.memory_query(self.conn, caller="bob", caller_namespace="engineering")
        bob_ids = {m["id"] for m in bob_res["memories"]}
        self.assertEqual(bob_ids, {pub["id"], ns_only["id"]})

        # Alice sees all three
        alice_res = store.memory_query(self.conn, caller="alice", caller_namespace="engineering")
        alice_ids = {m["id"] for m in alice_res["memories"]}
        self.assertEqual(alice_ids, {pub["id"], ns_only["id"], priv["id"]})

        # Courtesy filter: include_private=True or direct ID lookup opens any row transparently
        inc_res = store.memory_query(
            self.conn, caller="carol", caller_namespace="research", include_private=True
        )
        self.assertEqual({m["id"] for m in inc_res["memories"]}, {pub["id"], ns_only["id"], priv["id"]})
        direct_priv = store.memory_query(self.conn, ids=[priv["id"]], caller="carol")
        self.assertEqual(direct_priv["count"], 1)

    # ---- 5. Surprise-weighted MMR, exclude_ids, chunk scoring, budget cap & 2-slot head ----

    def test_surprise_mmr_exclude_ids_chunks_and_budget_cap(self) -> None:
        ids = []
        topics = [
            ("Kubernetes pod scheduling", "Kubernetes pod eviction and node affinity rules control multi-zone scheduling during cluster upgrades and rolling restarts."),
            ("Kubernetes pod scheduling variant", "Kubernetes pod eviction and node affinity rules govern multi-zone scheduling during rolling upgrades and cluster drains."),
            ("PostgreSQL vacuum tuning", "PostgreSQL autovacuum scale factor and freeze age prevent transaction ID wraparound on high-churn ledger tables."),
            ("TLS certificate renewal", "Automated ACME DNS-01 challenges renew wildcard TLS certificates without opening inbound port 80 on internal hosts."),
            ("Long memory with late needle", ("Filler architecture background paragraph about general system observability and metrics pipelines. " * 28) + "CRITICAL LATE NEEDLE: quantum flux capacitor calibration requires 42 millitesla coil bias."),
        ]
        for title, body in topics:
            r = store.memory_save(
                self.conn,
                title=title,
                content=body,
                author="alice",
                namespace="engineering",
                visibility="public",
                embedder=self.embedder,
            )
            ids.append(r["id"])

        # Verify long row got chunk embeddings and finds the late needle
        chunks = self.conn.execute(
            "SELECT COUNT(*) FROM memory_chunk_embeddings WHERE entry_id = ?", (ids[-1],)
        ).fetchone()[0]
        self.assertGreaterEqual(chunks, 2)

        late = search_mod.surprise_weighted_search(
            self.conn,
            query="quantum flux capacitor calibration 42 millitesla coil bias",
            k=5,
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertIn(ids[-1], [m["id"] for m in late["memories"]])

        # exclude_ids union with memory_recent
        excl = search_mod.surprise_weighted_search(
            self.conn,
            query="Kubernetes pod scheduling eviction",
            k=5,
            exclude_ids=[ids[0]],
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertNotIn(ids[0], [m["id"] for m in excl["memories"]])

        # Budget cap enforces min(k, budget_rows) with 2-slot head guarantee
        capped = search_mod.surprise_weighted_search(
            self.conn,
            query="Kubernetes pod scheduling",
            k=10,
            index_only=True,
            budget_chars=100,  # tiny budget -> floored at MMR_HEAD_SLOTS (2)
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertEqual(capped["count"], search_mod.MMR_HEAD_SLOTS)

        k_wins = search_mod.surprise_weighted_search(
            self.conn,
            query="Kubernetes pod scheduling",
            k=3,
            index_only=True,
            budget_chars=50000,  # huge budget -> k=3 ceiling still wins
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertEqual(k_wins["count"], 3)

    # ---- 6. Directed weighted links, 1-hop activation, visibility/supersession, link queue ----

    def test_directed_links_activation_and_link_queue(self) -> None:
        a = store.memory_save(
            self.conn,
            title="Primary deployment outage incident",
            content="A missing environment variable caused the billing worker to enter a crash loop immediately after release 2.4.",
            author="alice",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        b = store.memory_save(
            self.conn,
            title="Startup env validation rule",
            content="Every service must validate required environment variables at startup before accepting traffic or binding sockets.",
            author="alice",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        c_priv = store.memory_save(
            self.conn,
            title="Alice private incident reflection",
            content="Personal retrospective notes about the billing crash loop and follow-up checklist items for next sprint.",
            author="alice",
            namespace="engineering",
            visibility="private",
            embedder=self.embedder,
        )

        # Link queue automatically captured candidates on save of b
        q = links.list_link_queue(self.conn, caller="alice", caller_namespace="engineering")
        self.assertTrue(q["success"])
        self.assertGreaterEqual(q["waiting"], 1)

        # Settle queue pair (b, a) with directional strengths + why
        pair = next(p for p in q["pairs"] if p["new"]["id"] == b["id"] and p["cand"]["id"] == a["id"])
        settled = links.settle_link_queue(
            self.conn,
            caller="alice",
            caller_namespace="engineering",
            decisions=[
                {
                    "new_id": pair["new"]["id"],
                    "cand_id": pair["cand"]["id"],
                    "a_to_b": 2.0,
                    "b_to_a": 5.0,
                    "why": "outage directly caused the startup validation rule",
                    "persists": True,
                }
            ],
        )
        self.assertTrue(settled["success"])
        self.assertEqual(len(settled["made"]), 2)

        # Also link a -> c_priv (public owner) to verify visibility guard on 1-hop activation
        l_priv = links.memory_link(
            self.conn,
            from_id=a["id"],
            to_id=c_priv["id"],
            caller="alice",
            caller_namespace="engineering",
            strength=4.0,
            why="private reflection",
        )
        self.assertTrue(l_priv["success"])

        # Outsider searching for incident `a` gets 1-hop linked neighbor `b` (public), NOT `c_priv` (private)
        sr_carol = search_mod.surprise_weighted_search(
            self.conn,
            query="billing worker crash loop release 2.4",
            caller="carol",
            caller_namespace="research",
            embedder=self.embedder,
        )
        a_hit = next(m for m in sr_carol["memories"] if m["id"] == a["id"])
        linked_ids = [ln["id"] for ln in a_hit.get("linked", [])]
        self.assertIn(b["id"], linked_ids)
        self.assertNotIn(c_priv["id"], linked_ids)
        b_link = next(ln for ln in a_hit["linked"] if ln["id"] == b["id"])
        self.assertEqual(b_link["strength"], 5.0)
        self.assertEqual(b_link["why"], "outage directly caused the startup validation rule")

        # Graph export returns directed edges with why
        g = links.memory_graph(self.conn, min_strength=4.0)
        self.assertTrue(g["success"])
        self.assertGreaterEqual(g["count"], 2)

        # Unlink removes only the requested direction
        u = links.memory_unlink(self.conn, from_id=a["id"], to_id=c_priv["id"], caller="alice")
        self.assertTrue(u["success"])
        self.assertTrue(u["deleted"])

    # ---- 7. Per-scope nonsense-probe calibrated recall() ----

    def test_nonsense_probe_calibrated_recall(self) -> None:
        store.memory_save(
            self.conn,
            title="Distributed consensus Raft election timeout",
            content="In our Raft consensus cluster, election timeouts are randomized between 150ms and 300ms while heartbeat intervals run at 50ms.",
            author="alice",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        store.memory_save(
            self.conn,
            title="Vector quantization benchmark summary",
            content="Scalar int8 quantization cut embedding index RAM by 4x with less than 0.8 percent top-10 recall degradation.",
            author="alice",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        procedures.proc_save(
            self.conn,
            author="alice",
            namespace="engineering",
            title="Restart Raft follower cleanly",
            content="USE WHEN a Raft follower falls behind snapshot log.\nSTEPS: drain connections, restart daemon, verify term sync.",
            depends_on="proc:raftd",
            embedder=self.embedder,
        )

        # On-topic query -> strong band hit + full searched provenance
        good = recall_mod.recall(
            self.conn,
            query="Raft consensus election timeout heartbeat interval",
            caller="alice",
            caller_namespace="engineering",
            reach="all",
            embedder=self.embedder,
        )
        self.assertTrue(good["ok"])
        self.assertTrue(good["searched"]["complete"])
        self.assertIn("noise_band", good["searched"])
        self.assertEqual(good["searched"]["noise_band"]["probes"], len(recall_mod.CALIBRATION_PROBES))
        self.assertIn("coverage", good["searched"])
        self.assertEqual(good["hits"][0]["band"], "strong")
        self.assertFalse(good.get("all_in_noise", False))

        # Completely off-topic nonsense query -> weak/none band & all_in_noise=True
        noise = recall_mod.recall(
            self.conn,
            query="medieval icelandic wool weaving loom shuttle patterns",
            caller="alice",
            caller_namespace="engineering",
            reach="memories",
            embedder=self.embedder,
        )
        self.assertTrue(noise["ok"])
        self.assertTrue(noise.get("all_in_noise"))
        for hit in noise["hits"]:
            self.assertIn(hit["band"], ("weak", "none"))

    # ---- 8. Procedural memory: 3-field freshness, retired_constraint, verify, loud miss ----

    def test_procedural_memory_freshness_retired_constraint_and_loud_miss(self) -> None:
        # Procedure saved unverified + missing shape headers triggers shape_warning
        p1 = procedures.proc_save(
            self.conn,
            author="alice",
            namespace="engineering",
            title="Rotate TLS certificates on edge proxy",
            content="Run certbot renew --deploy-hook 'systemctl reload nginx' and confirm HTTPS handshake.",
            depends_on="path:scripts/rotate_tls.sh, url:https://acme-v02.api.letsencrypt.org",
            verified_now=False,
            embedder=self.embedder,
        )
        self.assertTrue(p1["ok"])
        self.assertIn("shape_warning", p1)

        # Updating content MUST NOT stamp verified_on
        upd = procedures.proc_update(
            self.conn,
            proc_id=p1["id"],
            content=(
                "USE WHEN edge proxy TLS certs are within 14 days of expiry.\n"
                "PRECONDITIONS: DNS-01 credentials present.\n"
                "STEPS: run certbot renew and reload nginx.\n"
                "FAILURE MODES: rate limit exceeded.\n"
                "VERIFY: openssl s_client shows new expiry."
            ),
            embedder=self.embedder,
        )
        self.assertTrue(upd["ok"])
        row = self.conn.execute("SELECT verified_on FROM procedures WHERE id = ?", (p1["id"],)).fetchone()
        self.assertIsNone(row["verified_on"])

        # proc_verify(ok=True) stamps verified_on
        ver = procedures.proc_verify(self.conn, proc_id=p1["id"], ok=True, note="tested in staging", host="ci-runner")
        self.assertTrue(ver["ok"])
        self.assertEqual(ver["stamped"], "verified_on")

        # Constraint records last_known_negative; retired_constraint is first-class
        c1 = procedures.proc_save(
            self.conn,
            author="alice",
            namespace="engineering",
            type="constraint",
            title="Legacy webhook API lacks batching",
            content="Webhook endpoint accepts only one payload per HTTP POST.",
            verified_now=True,
            host="ci-runner",
            embedder=self.embedder,
        )
        self.assertTrue(c1["ok"])
        rc1 = procedures.proc_save(
            self.conn,
            author="alice",
            namespace="engineering",
            type="retired_constraint",
            title="GraphQL bulk export was previously blocked",
            content="Bulk export now works via cursor pagination on API v3.",
            retired_reason="API v3 added cursor-based bulk export endpoint",
            verified_now=True,
            host="ci-runner",
            embedder=self.embedder,
        )
        self.assertTrue(rc1["ok"])

        # proc_ask hits matching procedure with read-time freshness and extracted USE WHEN
        hit = procedures.proc_ask(
            self.conn,
            query="rotate TLS certificates edge proxy nginx certbot",
            namespace="engineering",
            embedder=self.embedder,
        )
        self.assertFalse(hit["miss"])
        self.assertEqual(hit["hits"][0]["id"], p1["id"])
        self.assertIn("verified 0d ago on ci-runner", hit["hits"][0]["freshness"])
        self.assertTrue(hit["hits"][0]["use_when"].startswith("USE WHEN"))

        # proc_ask loud miss for unrelated topic
        miss = procedures.proc_ask(
            self.conn,
            query="sourdough starter hydration percentage fermentation",
            namespace="engineering",
            embedder=self.embedder,
        )
        self.assertTrue(miss["miss"])
        self.assertIn("first to ask", miss["message"])

        # proc_list lists retired_constraint with retired_reason in freshness
        listed = procedures.proc_list(self.conn, type="retired_constraint")
        self.assertEqual(len(listed), 1)
        self.assertIn("RETIRED constraint", listed[0]["freshness"])
        self.assertIn("cursor-based bulk export", listed[0]["freshness"])

    # ---- 9. Strict FastMCP _CheckedArgs rejects misspelled MCP arguments ----

    def test_strict_mcp_checked_args_rejects_misspelled_argument(self) -> None:
        async def _call(tool_name: str, args: dict):
            return await server.mcp.call_tool(tool_name, args)

        # Misspelled parameter `namesapce` instead of `namespace` must be rejected loudly
        with self.assertRaises(Exception) as ctx:
            asyncio.run(
                _call(
                    "memory_save",
                    {
                        "title": "Test strict args",
                        "content": "Checking that unknown arguments are forbidden.",
                        "author": "alice",
                        "namesapce": "engineering",  # deliberate typo
                    },
                )
            )
        err_msg = str(ctx.exception)
        self.assertIn("Not an argument: namesapce", err_msg)
        self.assertIn("namespace", err_msg)
        self.assertIn("Nothing was done", err_msg)

        # Valid call through FastMCP succeeds and returns valid JSON
        result = asyncio.run(
            _call(
                "memory_save",
                {
                    "title": "Strict args valid save",
                    "content": "Valid arguments pass FastMCP validation and persist cleanly to SQLite.",
                    "author": "alice",
                    "namespace": "engineering",
                },
            )
        )
        # FastMCP call_tool returns a list of TextContent blocks (or tuple depending on version)
        blocks = result[0] if isinstance(result, tuple) else result
        payload = json.loads(blocks[0].text)
        self.assertTrue(payload["success"])
        self.assertTrue(payload["embedded"])

    # ---- 10. Edge cases: linked-neighbor supersession stand-in, cycles, machine proposals, resolve/decay ----

    def test_linked_neighbor_supersession_and_unresolved_decay_bypass(self) -> None:
        anchor = store.memory_save(
            self.conn,
            title="Storage engine architecture overview",
            content="Storage engine architecture overview covering append-only logs, compaction intervals, and checkpoint guarantees.",
            author="alice",
            namespace="engineering",
            visibility="public",
            embedder=self.embedder,
        )
        old_target = store.memory_save(
            self.conn,
            title="Compaction runs hourly",
            content="Background storage compaction runs once every sixty minutes on idle replicas.",
            author="alice",
            namespace="engineering",
            session_date="2026-03-01",
            visibility="public",
            embedder=self.embedder,
        )
        new_target = store.memory_save(
            self.conn,
            title="Compaction runs continuously on write threshold",
            content="Background storage compaction now triggers automatically whenever WAL size exceeds 64 MB.",
            author="alice",
            namespace="engineering",
            session_date="2026-02-01",  # earlier date -> triggers warning, still succeeds
            visibility="public",
            embedder=self.embedder,
        )
        links.memory_link(
            self.conn,
            from_id=anchor["id"],
            to_id=old_target["id"],
            caller="alice",
            strength=5.0,
            why="compaction cadence is core to storage architecture",
        )

        # Machine mark without citing #old_id writes a proposal only (not direct superseded_by)
        prop = store.memory_supersede(
            self.conn,
            stale_id=old_target["id"],
            superseded_by=new_target["id"],
            actor="nightly-checker",
            reason="semantic overlap detected",
            machine=True,
        )
        self.assertTrue(prop["ok"])
        self.assertIn("proposed_superseded_by", prop)
        self.assertNotIn("superseded_by", prop)

        # Agent confirms direct mark; earlier session_date produces a warning
        direct = store.memory_supersede(
            self.conn,
            stale_id=old_target["id"],
            superseded_by=new_target["id"],
            actor="alice",
            reason="threshold-based compaction replaced hourly timer",
            machine=False,
        )
        self.assertTrue(direct["ok"])
        self.assertIn("warning", direct)

        # Cycle refused
        cyc = store.memory_supersede(
            self.conn,
            stale_id=new_target["id"],
            superseded_by=old_target["id"],
            actor="alice",
            reason="attempt cycle",
        )
        self.assertFalse(cyc["ok"])
        self.assertEqual(cyc["error"], "cycle")

        # 1-hop activation on anchor replaces superseded neighbor old_target with new_target
        # Use k=1 so new_target is not already in the primary hits (held_ids)
        sr = search_mod.surprise_weighted_search(
            self.conn,
            query="Storage engine architecture overview append-only logs",
            k=1,
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        self.assertEqual(len(sr["memories"]), 1)
        hit = sr["memories"][0]
        self.assertEqual(hit["id"], anchor["id"])
        linked_by_id = {ln["id"]: ln for ln in hit.get("linked", [])}
        self.assertNotIn(old_target["id"], linked_by_id)
        self.assertIn(new_target["id"], linked_by_id)
        self.assertEqual(linked_by_id[new_target["id"]].get("stands_for_superseded"), 1)

        # Unresolved flag bypasses stored decay while keeping raw sim_to_query intact
        open_item = store.memory_save(
            self.conn,
            title="Open migration checklist item",
            content="Verify zero-downtime schema migration path before enabling foreign key cascade on production shards.",
            author="alice",
            namespace="engineering",
            visibility="public",
            unresolved="waiting on staging soak test",
            importance=4,
            embedder=self.embedder,
        )
        self.conn.execute(
            "UPDATE memories SET decayed_weight = 0.2 WHERE id IN (?, ?)",
            (anchor["id"], open_item["id"]),
        )
        self.conn.commit()
        decayed = search_mod.surprise_weighted_search(
            self.conn,
            query="zero-downtime schema migration staging soak test",
            decay=True,
            caller="alice",
            caller_namespace="engineering",
            embedder=self.embedder,
        )
        open_hit = next(m for m in decayed["memories"] if m["id"] == open_item["id"])
        self.assertEqual(open_hit["sim_to_query"], open_hit["ranking_score"])

        # Resolve clears unresolved; restore puts it back
        res = store.memory_resolve(self.conn, open_item["id"], actor="alice", reason="soak test passed")
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "resolved")
        unres = store.memory_restore(self.conn, open_item["id"], res["history_id"], actor="alice")
        self.assertTrue(unres["ok"])
        self.assertEqual(unres["unresolved"], "waiting on staging soak test")


if __name__ == "__main__":
    unittest.main()
