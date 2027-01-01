#!/usr/bin/env python3
"""Unit tests for tool_fts.py."""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

import tool_fts as tf


class TestToolFTS(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "store.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_small_passthrough_and_large_bm25_porter(self) -> None:
        out, ref = tf.maybe_offload("short ok output", "ctx_run", self.db_path, threshold=500)
        self.assertEqual(out, "short ok output")
        self.assertIsNone(ref)

        filler = "".join(f"INFO line {i}: normal heartbeat tick ok\n" for i in range(400))
        needle = "## Failure Section\nERROR: database connection refused on port 5432 during migration\n"
        big = filler + needle + filler

        preview, ref = tf.maybe_offload(big, "ctx_run", self.db_path, threshold=6000)
        self.assertIsNotNone(ref)
        self.assertIn(f"ref_id={ref}", preview)
        self.assertIn("Headings: ## Failure Section", preview)
        self.assertLess(len(preview), 2000)

        store = tf.ToolOutputStore(self.db_path)
        res = store.search(ref, "connections refused 5432", limit=5)
        self.assertTrue(res["ok"])
        self.assertTrue(res["matches"])
        self.assertIn("port 5432", res["matches"][0]["body"])

        c0 = store.search(ref, chunk=0)
        self.assertTrue(c0["ok"])
        self.assertEqual(c0["matches"][0]["chunk"], 0)

        oob = store.search(ref, chunk=9999)
        self.assertFalse(oob["ok"])

        bad = store.search("deadbeef", "anything")
        self.assertFalse(bad["ok"])

    def test_chunk_text_headings_and_empty(self) -> None:
        self.assertEqual(tf._chunk_text(""), [("", "")])

        doc = (
            "# Overview\r\n"
            + "alpha beta gamma line\r\n" * 15
            + "## Section Two\r\n"
            + "body of section two\r\n"
            + "def compute_total():\r\n    return 1\r\n"
        )
        chunks = tf._chunk_text(doc, max_chars=1200)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0][0], "# Overview")
        self.assertIn(chunks[1][0], ("## Section Two", "def compute_total():"))

    def test_sanitize_fts_query_operators_and_cap(self) -> None:
        q = tf._sanitize_fts_query("NOT NULL /var/log/app.log foo-bar:8080 *** ???")
        self.assertEqual(q, '"NOT" NULL "/var/log/app.log" "foo-bar:8080"')

        many = tf._sanitize_fts_query(" ".join(f"t{i}" for i in range(20)))
        self.assertEqual(len(many.split()), 12)

        self.assertEqual(tf._sanitize_fts_query("!!! ??? ***"), "")

    def test_boolean_keyword_search_and_empty_query(self) -> None:
        store = tf.ToolOutputStore(self.db_path)
        body = ("filler line\n" * 80) + "ERROR: column user_id violates NOT NULL constraint\n"
        info = store.index(body, tool_name="pg_log")
        res = store.search(info["ref_id"], "NOT NULL constraint")
        self.assertTrue(res["ok"])
        self.assertTrue(res["matches"])
        self.assertIn("NOT NULL", res["matches"][0]["body"])

        empty_res = store.search(info["ref_id"], "", limit=2)
        self.assertTrue(empty_res["ok"])
        self.assertLessEqual(len(empty_res["matches"]), 2)
        self.assertGreaterEqual(len(empty_res["matches"]), 1)

    def test_heading_bm25_weighting(self) -> None:
        store = tf.ToolOutputStore(self.db_path)
        doc = (
            "## General Logs\n"
            + ("ordinary event mentioning calibration once\n" + "filler text line\n" * 25)
            + "## Calibration Failure\n"
            + "sensor calibration drifted beyond tolerance\n"
            + ("filler text line\n" * 25)
        )
        info = store.index(doc, tool_name="diag")
        res = store.search(info["ref_id"], "calibration", limit=2)
        self.assertTrue(res["ok"])
        self.assertEqual(res["matches"][0]["heading"], "## Calibration Failure")

    def test_tool_wrapper_and_schema(self) -> None:
        self.assertEqual(tf.SCHEMA["function"]["name"], "SearchOutput")
        err = json.loads(tf.tool("not-a-dict", self.db_path))  # type: ignore[arg-type]
        self.assertFalse(err["ok"])

        info = tf.ToolOutputStore(self.db_path).index("needle_alpha_99\n" * 10, tool_name="demo")
        out = json.loads(tf.tool({"ref_id": info["ref_id"], "query": "needle_alpha_99"}, self.db_path))
        self.assertTrue(out["ok"])
        self.assertEqual(len(out["matches"]), 1)

    def test_cli_index_search_and_run_timeout(self) -> None:
        big_file = os.path.join(self._tmp.name, "sample.log")
        content = (
            "normal line alpha beta\n" * 250
            + "## Target Alert\nFATAL: widget_flux_capacitor overheated at 999C\n"
            + "normal line gamma delta\n" * 250
        )
        with open(big_file, "w", encoding="utf-8") as f:
            f.write(content)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = tf.main(["--db", self.db_path, "index", "--file", big_file, "--threshold", "1000"])
        self.assertEqual(rc, 0)
        preview = buf.getvalue()
        m = re.search(r"ref_id=([0-9a-f]+)", preview)
        self.assertIsNotNone(m)
        ref_id = m.group(1)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = tf.main(["--db", self.db_path, "search", ref_id, "--query", "widget_flux_capacitor overheated"])
        self.assertEqual(rc, 0)
        res = json.loads(buf.getvalue())
        self.assertTrue(res["ok"])
        self.assertIn("999C", res["matches"][0]["body"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = tf.main(["--db", self.db_path, "run", "echo ok_cli"])
        self.assertEqual(rc, 0)
        self.assertIn("[exit 0]\nok_cli", buf.getvalue())

        start = time.monotonic()
        timeout_out = tf.run_command("sleep 30 & sleep 30", db_path=self.db_path, timeout=1)
        elapsed = time.monotonic() - start
        self.assertIn("[error] command timed out after 1s", timeout_out)
        self.assertLess(elapsed, 5.0)

    def test_default_db_path_env(self) -> None:
        with mock.patch.dict(os.environ, {"CTX_FTS_DB": "/tmp/custom_ctx_fts.db"}, clear=False):
            self.assertEqual(tf.default_db_path(), "/tmp/custom_ctx_fts.db")


if __name__ == "__main__":
    unittest.main()
