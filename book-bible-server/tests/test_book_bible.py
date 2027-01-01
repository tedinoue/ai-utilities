"""Unit tests for book_bible_server using an isolated temporary SQLite database."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import book_bible_server as bbs


class BookBibleServerTest(unittest.TestCase):
    """End-to-end tests covering all 17 MCP tools and CLI configuration."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_bible.db")
        bbs.set_db_path(self.db_path)
        bbs.set_default_project("meridian")
        bbs._initialized_dbs.clear()
        bbs.init_db(self.db_path)

    def tearDown(self) -> None:
        bbs.set_db_path(None)
        bbs.set_default_project(None)
        bbs._initialized_dbs.clear()
        self._tmpdir.cleanup()

    # ------------------------------------------------------------------
    # Projects & Entry CRUD
    # ------------------------------------------------------------------

    def test_create_project_and_auto_registration(self) -> None:
        res = json.loads(
            bbs.bible_create_project(
                "meridian",
                title="Station Meridian",
                description="Orbital research mystery",
            )
        )
        self.assertTrue(res["success"])
        self.assertTrue(res["created"])
        self.assertEqual(res["project"]["title"], "Station Meridian")

        # Updating an existing project preserves/updates metadata cleanly
        upd = json.loads(
            bbs.bible_create_project(
                "meridian",
                description="Revised orbital mystery",
            )
        )
        self.assertTrue(upd["success"])
        self.assertFalse(upd["created"])
        self.assertEqual(upd["project"]["title"], "Station Meridian")
        self.assertEqual(upd["project"]["description"], "Revised orbital mystery")

        # Auto-creating a brand-new project on bible_add_entry
        add_res = json.loads(
            bbs.bible_add_entry(
                project="iron-harbor",
                category="location",
                name="Drydock Nine",
                summary="Decommissioned submarine pen converted into a market.",
            )
        )
        self.assertTrue(add_res["success"])
        stats = json.loads(bbs.bible_stats())
        project_ids = [p["project"] for p in stats["projects"]]
        self.assertIn("meridian", project_ids)
        self.assertIn("iron-harbor", project_ids)

    def test_add_lookup_update_and_duplicate_rejection(self) -> None:
        created = json.loads(
            bbs.bible_add_entry(
                project="meridian",
                category="character",
                name="Dr. Elena Vance",
                summary="Lead astrophysicist aboard Meridian Station.",
                detail="Recruited from Zurich Observatory after the 2144 flare survey.",
                tags="pov, act_1",
            )
        )
        self.assertTrue(created["success"])
        self.assertIsInstance(created["id"], int)

        # Duplicate name in same project is rejected
        dup = json.loads(
            bbs.bible_add_entry(
                project="meridian",
                category="character",
                name="Dr. Elena Vance",
                summary="Duplicate attempt",
            )
        )
        self.assertFalse(dup["success"])
        self.assertIn("already exists", dup["message"])

        # Exact, case-insensitive, and fuzzy lookup
        exact = json.loads(bbs.bible_lookup("Dr. Elena Vance"))
        self.assertTrue(exact["found"])
        self.assertEqual(exact["entry"]["tags"], ["act_1", "pov"])

        fuzzy = json.loads(bbs.bible_lookup("elena"))
        self.assertTrue(fuzzy["found"])
        self.assertEqual(fuzzy["entry"]["name"], "Dr. Elena Vance")

        missing = json.loads(bbs.bible_lookup("Nonexistent Person"))
        self.assertFalse(missing["found"])

        # Update summary + rename entry
        updated = json.loads(
            bbs.bible_update_entry(
                name="Dr. Elena Vance",
                summary="Acting Chief Science Officer aboard Meridian Station.",
                new_name="Dr. Elena Vance-Korr",
            )
        )
        self.assertTrue(updated["success"])

        full = json.loads(bbs.bible_lookup("Vance-Korr", depth="full"))
        self.assertTrue(full["found"])
        self.assertEqual(
            full["entry"]["summary"],
            "Acting Chief Science Officer aboard Meridian Station.",
        )
        self.assertIn("chapter_refs", full["entry"])

    # ------------------------------------------------------------------
    # Attributes & Chapter References
    # ------------------------------------------------------------------

    def test_attributes_and_chapter_references(self) -> None:
        bbs.bible_add_entry(
            project="meridian",
            category="character",
            name="Captain Marcus Hale",
            summary="Station commander nearing retirement.",
        )

        # Add attribute with automatic chapter reference
        attr_res = json.loads(
            bbs.bible_add_attribute(
                name="Captain Marcus Hale",
                key="age",
                value="54",
                chapter_number=1,
                chapter_context="Personnel dossier opened in docking bay scene",
            )
        )
        self.assertTrue(attr_res["success"])

        # Update attribute value and status
        upd_res = json.loads(
            bbs.bible_update_attribute(
                name="Captain Marcus Hale",
                key="age",
                value="55",
                status="unverified",
            )
        )
        self.assertTrue(upd_res["success"])

        # Add explicit chapter reference linked to attribute
        ref_res = json.loads(
            bbs.bible_add_chapter_ref(
                entry_name="Captain Marcus Hale",
                chapter_number=4,
                context="Mentions his fifty-fifth birthday during watch rotation",
                attribute_key="age",
                chapter_title="Quiet Shift",
                page_or_section="scene 2",
            )
        )
        self.assertTrue(ref_res["success"])

        # Linking a nonexistent attribute returns clean failure
        bad_ref = json.loads(
            bbs.bible_add_chapter_ref(
                entry_name="Captain Marcus Hale",
                chapter_number=4,
                context="Invalid attribute key",
                attribute_key="nonexistent_key",
            )
        )
        self.assertFalse(bad_ref["success"])

        # Inspect chapter 4
        ch4 = json.loads(bbs.bible_chapter(4))
        self.assertEqual(ch4["chapter"], 4)
        self.assertEqual(len(ch4["entries"]), 1)
        entry_ch4 = ch4["entries"][0]
        self.assertEqual(entry_ch4["name"], "Captain Marcus Hale")
        self.assertEqual(entry_ch4["chapter_title"], "Quiet Shift")
        self.assertEqual(entry_ch4["facts"][0]["attribute"], {"age": "55"})

        # Full lookup shows both chapter refs
        full = json.loads(bbs.bible_lookup("Captain Marcus Hale", depth="full"))
        self.assertEqual(len(full["entry"]["chapter_refs"]), 2)

    # ------------------------------------------------------------------
    # Relationships & Multi-Hop Graph Traversal
    # ------------------------------------------------------------------

    def test_relationships_one_and_two_hops(self) -> None:
        bbs.bible_add_entry("meridian", "character", "Dr. Elena Vance", "Astrophysicist")
        bbs.bible_add_entry("meridian", "location", "Meridian Station", "Orbital lab")
        bbs.bible_add_entry("meridian", "technology", "Helios Array", "Deep-space interferometer")
        bbs.bible_add_entry("meridian", "organization", "Orbital Directorate", "Funding body")

        r1 = json.loads(
            bbs.bible_add_relationship(
                "Dr. Elena Vance",
                "Meridian Station",
                "assigned_to",
                description="Three-year research rotation",
            )
        )
        self.assertTrue(r1["success"])
        bbs.bible_add_relationship(
            "Helios Array",
            "Meridian Station",
            "mounted_on",
            description="Anchored to dorsal truss",
        )
        bbs.bible_add_relationship(
            "Meridian Station",
            "Orbital Directorate",
            "operated_by",
        )

        hop1 = json.loads(bbs.bible_relationships("Dr. Elena Vance", depth=1))
        self.assertTrue(hop1["found"])
        self.assertEqual(hop1["count"], 1)
        self.assertEqual(hop1["relationships"][0]["related_name"], "Meridian Station")

        hop2 = json.loads(bbs.bible_relationships("Dr. Elena Vance", depth=2))
        self.assertEqual(hop2["count"], 3)
        names = {r["related_name"] for r in hop2["relationships"]}
        self.assertEqual(
            names, {"Meridian Station", "Helios Array", "Orbital Directorate"}
        )
        via_entries = [r for r in hop2["relationships"] if "via" in r]
        self.assertEqual(len(via_entries), 2)
        self.assertTrue(all(r["via"] == "Meridian Station" for r in via_entries))

        filtered = json.loads(
            bbs.bible_relationships("Meridian Station", relationship_type="mounted_on")
        )
        self.assertEqual(filtered["count"], 1)
        self.assertEqual(filtered["relationships"][0]["related_name"], "Helios Array")

    # ------------------------------------------------------------------
    # Tags & FTS5 Search
    # ------------------------------------------------------------------

    def test_tags_and_fts5_search(self) -> None:
        bbs.bible_add_entry(
            project="meridian",
            category="technology",
            name="Cryo-Relay Module",
            summary="Superconducting telemetry buffer in Sector 4.",
            detail="Logs encrypted laser bursts from outer-system probes.",
            tags="act_1, hardware",
        )
        bbs.bible_add_entry(
            project="meridian",
            category="location",
            name="Observation Cupola",
            summary="Reinforced viewport facing the nadir docking ring.",
            detail="Frequent meeting spot for crew briefings.",
            tags="act_2",
        )

        # Adding tag and verifying duplicate tag is idempotent
        t1 = json.loads(bbs.bible_add_tag("Cryo-Relay Module", "evidence"))
        t2 = json.loads(bbs.bible_add_tag("Cryo-Relay Module", "evidence"))
        self.assertTrue(t1["success"])
        self.assertTrue(t2["success"])
        looked = json.loads(bbs.bible_lookup("Cryo-Relay Module"))
        self.assertEqual(looked["entry"]["tags"].count("evidence"), 1)

        # Hyphenated / punctuation search does not trigger FTS5 syntax error
        hyphen_search = json.loads(bbs.bible_search("Cryo-Relay"))
        self.assertEqual(hyphen_search["count"], 1)
        self.assertEqual(hyphen_search["results"][0]["name"], "Cryo-Relay Module")

        # Multi-word OR search matches both entries
        or_search = json.loads(bbs.bible_search("telemetry viewport", project="meridian"))
        self.assertEqual(or_search["count"], 2)

        # Tag + category filtering
        tag_search = json.loads(
            bbs.bible_search("telemetry viewport", tags="evidence", category="technology")
        )
        self.assertEqual(tag_search["count"], 1)
        self.assertEqual(tag_search["results"][0]["name"], "Cryo-Relay Module")

        # Empty query returns empty list cleanly
        empty_search = json.loads(bbs.bible_search("   "))
        self.assertEqual(empty_search["count"], 0)

        # Updating detail syncs FTS5 triggers immediately
        bbs.bible_update_entry(
            "Observation Cupola",
            detail="Contains a hidden acoustic transducer beneath the deck plate.",
        )
        post_update = json.loads(bbs.bible_search("transducer"))
        self.assertEqual(post_update["count"], 1)
        self.assertEqual(post_update["results"][0]["name"], "Observation Cupola")

    # ------------------------------------------------------------------
    # Timeline & Plot Threads
    # ------------------------------------------------------------------

    def test_timeline_ordering_and_filters(self) -> None:
        # Insert out of chronological order to verify date-based sorting
        bbs.bible_add_entry("meridian", "timeline_event", "Signal Blackout", "Relay goes silent")
        bbs.bible_add_attribute("Signal Blackout", "date", "2148-03-19", chapter_number=3)

        bbs.bible_add_entry("meridian", "timeline_event", "Station Commissioning", "Meridian enters orbit")
        bbs.bible_add_attribute("Station Commissioning", "date", "2141-09-02", chapter_number=1)

        bbs.bible_add_entry("meridian", "timeline_event", "Docking Lockout", "Airlock B sealed")
        bbs.bible_add_attribute("Docking Lockout", "date", "2148-03-21", chapter_number=5)

        all_events = json.loads(bbs.bible_timeline(project="meridian"))
        self.assertEqual(
            [e["name"] for e in all_events["events"]],
            ["Station Commissioning", "Signal Blackout", "Docking Lockout"],
        )

        # Date window filter
        window = json.loads(
            bbs.bible_timeline(
                start_date="2148-01-01",
                end_date="2148-03-20",
                project="meridian",
            )
        )
        self.assertEqual([e["name"] for e in window["events"]], ["Signal Blackout"])

        # Chapter range filter
        ch_window = json.loads(
            bbs.bible_timeline(chapter_start=3, chapter_end=5, project="meridian")
        )
        self.assertEqual(
            [e["name"] for e in ch_window["events"]],
            ["Signal Blackout", "Docking Lockout"],
        )

    def test_plot_threads_open_resolved_all(self) -> None:
        bbs.bible_add_entry("meridian", "plot_thread", "Altered Telemetry Log", "Who wiped 14 minutes?")
        bbs.bible_add_entry("meridian", "plot_thread", "Missing Cargo Seal", "Container 7B opened early")
        bbs.bible_add_chapter_ref("Altered Telemetry Log", 2, "Discovered during night shift")

        # Mark second thread resolved (deprecated)
        bbs.bible_verify("Missing Cargo Seal", "deprecated")

        open_threads = json.loads(bbs.bible_threads(status="open", project="meridian"))
        self.assertEqual([t["name"] for t in open_threads["threads"]], ["Altered Telemetry Log"])
        self.assertEqual(len(open_threads["threads"][0]["chapter_refs"]), 1)

        resolved_threads = json.loads(bbs.bible_threads(status="resolved", project="meridian"))
        self.assertEqual([t["name"] for t in resolved_threads["threads"]], ["Missing Cargo Seal"])

        all_threads = json.loads(bbs.bible_threads(status="all", project="meridian"))
        self.assertEqual(all_threads["count"], 2)

    # ------------------------------------------------------------------
    # Verification, Retcons, History Audit Log & Stats
    # ------------------------------------------------------------------

    def test_verify_history_audit_log_and_stats(self) -> None:
        bbs.bible_add_entry(
            project="meridian",
            category="world_rule",
            name="Laser Comms Latency",
            summary="Round-trip light delay to Earth ground control.",
            status="unverified",
        )
        bbs.bible_add_attribute(
            name="Laser Comms Latency",
            key="round_trip_seconds",
            value="4.2",
            status="unverified",
        )

        # Invalid status rejected
        bad = json.loads(bbs.bible_verify("Laser Comms Latency", "maybe"))
        self.assertFalse(bad["success"])

        # Verify attribute and entry
        v_attr = json.loads(
            bbs.bible_verify(
                "Laser Comms Latency",
                status="confirmed",
                attribute_key="round_trip_seconds",
            )
        )
        self.assertTrue(v_attr["success"])

        v_entry = json.loads(bbs.bible_verify("Laser Comms Latency", status="confirmed"))
        self.assertTrue(v_entry["success"])

        # Deprecate and then restore (confirming deprecated entries remain verifiable)
        bbs.bible_verify("Laser Comms Latency", status="deprecated")
        hidden = json.loads(bbs.bible_lookup("Laser Comms Latency"))
        self.assertFalse(hidden["found"])
        shown = json.loads(bbs.bible_lookup("Laser Comms Latency", include_deprecated=True))
        self.assertTrue(shown["found"])

        restored = json.loads(bbs.bible_verify("Laser Comms Latency", status="retconned"))
        self.assertTrue(restored["success"])

        # Inspect change history audit log
        hist = json.loads(
            bbs.bible_history(days=7, project="meridian", entry_name="Laser Comms Latency")
        )
        self.assertEqual(hist["count"], 1)
        actions = [c["action"] for c in hist["changes"]]
        self.assertIn("create", actions)
        self.assertIn("add_attribute", actions)
        self.assertIn("verify", actions)

        # Confirm verify transition recorded old_value -> new_value
        retcon_event = next(
            c for c in hist["changes"] if c["action"] == "verify" and c["new_value"] == "retconned"
        )
        self.assertEqual(retcon_event["old_value"], "deprecated")
        self.assertEqual(retcon_event["field"], "status")

        # Stats reflect status breakdown & counts
        stats = json.loads(bbs.bible_stats(project="meridian"))
        self.assertEqual(len(stats["projects"]), 1)
        proj_stat = stats["projects"][0]
        self.assertEqual(proj_stat["total_entries"], 1)
        self.assertEqual(proj_stat["retconned"], 1)
        self.assertEqual(proj_stat["attributes"], 1)

    # ------------------------------------------------------------------
    # CLI & Environment Configuration
    # ------------------------------------------------------------------

    def test_cli_init_only_and_env_db_path(self) -> None:
        cli_db = os.path.join(self._tmpdir.name, "nested", "cli_test.db")
        script = str(Path(__file__).resolve().parent.parent / "book_bible_server.py")
        proc = subprocess.run(
            [sys.executable, script, "--db", cli_db, "--init-only"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(cli_db, proc.stdout)
        self.assertTrue(os.path.exists(cli_db))

        # Test BOOK_BIBLE_DB env var resolution
        bbs.set_db_path(None)
        old_env = os.environ.get("BOOK_BIBLE_DB")
        try:
            os.environ["BOOK_BIBLE_DB"] = cli_db
            self.assertEqual(bbs.get_db_path(), cli_db)
        finally:
            if old_env is None:
                os.environ.pop("BOOK_BIBLE_DB", None)
            else:
                os.environ["BOOK_BIBLE_DB"] = old_env


if __name__ == "__main__":
    unittest.main()
