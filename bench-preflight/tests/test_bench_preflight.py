#!/usr/bin/env python3
"""Offline unit tests for bench_preflight.py.

Uses temporary git repositories and loopback HTTP mock servers with zero
external network access or third-party dependencies.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import http.server
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench_preflight as BP


class _MockServer:
    """Loopback HTTP server for testing --endpoint probes cleanly under -W error."""

    def __init__(self, payload: bytes, status: int = 200, content_type: str = "application/json") -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                pass

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}/metrics"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        return self.url

    def __exit__(self, *exc: Any) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=5)


class BenchPreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bench_preflight_test_")
        self.root = Path(self._tmp.name)
        self.pkg = self.root / "pkg"
        self.pkg.mkdir()

        self.deep_py = self.pkg / "deep_mod.py"
        self.deep_py.write_text("X = 1\n", encoding="utf-8")

        self.helper_py = self.pkg / "helper_mod.py"
        self.helper_py.write_text(
            "from deep_mod import X\nimport some_external_pkg.submod\n",
            encoding="utf-8",
        )

        self.second_py = self.pkg / "second_runner.py"
        self.second_py.write_text("Y = 1\n", encoding="utf-8")

        self.runner_py = self.pkg / "sample_runner.py"
        self.runner_py.write_text(
            "# comment truncate_log should not fire\n"
            "def run_cmd(out):\n"
            "    clipped = truncate_log(out[:8000])\n"
            "    tail = out[-4096:]\n"
            "    MAX_CHARS = 4000\n"
            "    ok = out[:3]\n"
            "    return clipped, tail, MAX_CHARS, ok\n"
            "def late():\n"
            "    import helper_mod\n",
            encoding="utf-8",
        )

        self.smoke_log = self.root / "smoke_2items.json"
        self.smoke_log.write_text('{"items": 2, "ok": true}\n', encoding="utf-8")

        self.stages_path = self.root / "stages.json"
        self.stages_path.write_text(
            json.dumps({"worker": {"ran": 2, "errors": 0}, "critic": {"ran": 1, "errors": 0}}),
            encoding="utf-8",
        )

        self._git("init", "-q")
        self._git("add", "pkg")
        self._git("commit", "-q", "-m", "initial reviewed commit")
        self.sha = self._git("rev-parse", "HEAD")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _git(self, *args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(self.root), "-c", "user.name=tester", "-c", "user.email=t@example.invalid", *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = BP.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def _sign(
        self,
        *,
        overrides: dict[str, str] | None = None,
        drop: tuple[str, ...] = (),
        extra_args: list[str] | None = None,
        name: str = "run1",
    ) -> tuple[int, str, str, Path]:
        out_path = self.root / name / "launch_record.json"
        base: dict[str, str] = {
            "--out": str(out_path),
            "--runner": str(self.runner_py),
            "--repo": str(self.root),
            "--smoke-artifact": str(self.smoke_log),
            "--server-snapshot": "engine=v1.0 model=test-32b mem=64GiB",
            "--truncation-audit": "inspected lines 3-5; display preview only",
            "--grader-control": "pos=1/1 pass, neg=0/1 fail, nonzero_rc=error, isolated=yes",
            "--design": "paired armA vs armB primary=resolved_rate",
            "--reader-schedule": "scheduled raw-trace check at 5/10/15m",
            "--code-author": "alice",
            "--reviewer": "bob",
            "--reviewed-commit": self.sha,
            "--review-record": "PR #12: 2 findings, both fixed",
            "--stage-counts": str(self.stages_path),
            "--signed-by": "bob",
        }
        if overrides:
            base.update(overrides)
        argv: list[str] = []
        for flag, val in base.items():
            if flag not in drop:
                argv.extend([flag, val])
        if extra_args:
            argv.extend(extra_args)
        rc, out, err = self._run_cli(argv)
        return rc, out, err, Path(base["--out"])

    # --- 1. Static truncation detection & explicit sign-off ---

    def test_scan_truncation_detects_patterns_and_ignores_comments_and_small_slices(self) -> None:
        hits = BP.scan_truncation([str(self.runner_py)])
        hit_lines = {h["line"] for h in hits}
        self.assertEqual(hit_lines, {3, 4, 5, 7})
        by_line = {h["line"]: set(h["kinds"]) for h in hits}
        self.assertEqual(by_line[3], {"truncate_ident", "head_slice"})
        self.assertEqual(by_line[4], {"tail_slice"})
        self.assertEqual(by_line[5], {"max_chars_or_len"})
        self.assertEqual(by_line[7], {"max_chars_or_len"})

    def test_scan_only_cli_modes(self) -> None:
        rc, out, err = self._run_cli(["--scan-only", "--runner", str(self.runner_py)])
        self.assertEqual(rc, 0, err)
        self.assertIn("truncation_scan: 4 hit(s)", out)

        rc_no_runner, _, err_no = self._run_cli(["--scan-only"])
        self.assertEqual(rc_no_runner, 2)
        self.assertIn("--scan-only requires", err_no)

        rc_missing, _, err_miss = self._run_cli(["--scan-only", "--runner", str(self.root / "missing.py")])
        self.assertEqual(rc_missing, 1)
        self.assertIn("runner file not found", err_miss)

    def test_truncation_signoff_required_and_helper_hits_captured(self) -> None:
        # Missing --truncation-audit blocks signing
        rc, _, err, out_path = self._sign(drop=("--truncation-audit",), name="no_audit")
        self.assertEqual(rc, 1)
        self.assertIn("--truncation-audit", err)
        self.assertFalse(out_path.exists())

        # Add a truncation site inside a transitive local helper module, commit it, and sign
        self.deep_py.write_text("X = 1\ndef clip(s):\n    return s[:2048]\n", encoding="utf-8")
        self._git("add", "pkg/deep_mod.py")
        self._git("commit", "-q", "-m", "add helper slice")
        new_sha = self._git("rev-parse", "HEAD")

        rc, _, err, receipt_path = self._sign(
            overrides={"--reviewed-commit": new_sha, "--truncation-audit": "inspected runner + deep_mod.py"},
            name="with_helper_hit",
        )
        self.assertEqual(rc, 0, err)
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        hit_files = {Path(h["file"]).name for h in data["truncation_scan_hits"]}
        self.assertEqual(hit_files, {"sample_runner.py", "deep_mod.py"})
        self.assertEqual(data["truncation_audit"], "inspected runner + deep_mod.py")

    # --- 2. Recursive AST import hashing & reviewed git SHA ---

    def test_recursive_ast_imports_hashed_and_unchecked_imports_recorded(self) -> None:
        rc, out, err, receipt_path = self._sign(overrides={"--reviewed-commit": self.sha[:8]}, name="short_sha")
        self.assertEqual(rc, 0, err)
        self.assertIn("some_external_pkg.submod", out)

        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(data["code_review"]["commit"], self.sha)
        self.assertEqual(
            {Path(p).name for p in data["runner_sha256"]},
            {"sample_runner.py", "helper_mod.py", "deep_mod.py"},
        )
        self.assertEqual(data["unchecked_imports"], ["some_external_pkg.submod"])

    def test_modified_local_helper_caught_at_sign_and_verify(self) -> None:
        rc, _, err, receipt_path = self._sign(name="helper_edit")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._run_cli(["--verify", str(receipt_path)])[0], 0)

        # Modify transitively imported deep_mod.py after signing
        self.deep_py.write_text("X = 999\n", encoding="utf-8")

        rc_v, _, err_v = self._run_cli(["--verify", str(receipt_path)])
        self.assertEqual(rc_v, 1)
        self.assertIn("deep_mod.py", err_v)
        self.assertIn("code changed since", err_v)

        rc_s, _, err_s, out_s = self._sign(name="helper_dirty_sign")
        self.assertEqual(rc_s, 1)
        self.assertIn("deep_mod.py differs from reviewed commit", err_s)
        self.assertFalse(out_s.exists())

    def test_modified_entrypoint_and_second_runner_blocked(self) -> None:
        rc, _, err, receipt_path = self._sign(name="entry_edit")
        self.assertEqual(rc, 0, err)

        # Edit second explicitly-passed --runner
        self.second_py.write_text("Y = 2\n", encoding="utf-8")
        rc_two, _, err_two, _ = self._sign(extra_args=["--runner", str(self.second_py)], name="two_runners")
        self.assertEqual(rc_two, 1)
        self.assertIn("second_runner.py differs from reviewed commit", err_two)

        # Edit main runner after signing
        self.runner_py.write_text(self.runner_py.read_text(encoding="utf-8") + "# drift\n", encoding="utf-8")
        rc_v, _, err_v = self._run_cli(["--verify", str(receipt_path)])
        self.assertEqual(rc_v, 1)
        self.assertIn("sample_runner.py", err_v)

        rc_s, _, err_s, _ = self._sign(name="entry_dirty_sign")
        self.assertEqual(rc_s, 1)
        self.assertIn("differs from reviewed commit", err_s)

    def test_reviewed_commit_rejects_moving_refs_hex_branch_unknown_untracked_and_syntax_error(self) -> None:
        branch_name = self._git("branch", "--show-current") or "master"
        for ref in ("HEAD", "@", ":0", branch_name):
            rc, _, err, _ = self._sign(overrides={"--reviewed-commit": ref}, name=f"ref_{ref.strip(':')}")
            self.assertEqual(rc, 1)
            self.assertIn("must be a commit sha", err)

        rc_bad, _, err_bad, _ = self._sign(overrides={"--reviewed-commit": "deadbeef"}, name="unknown_sha")
        self.assertEqual(rc_bad, 1)
        self.assertIn("not found in the repo", err_bad)

        # Hex-looking branch name pointing to HEAD must be rejected
        self._git("branch", "cafe1234")
        rc_hex, _, err_hex, _ = self._sign(overrides={"--reviewed-commit": "cafe1234"}, name="hex_branch")
        self.assertEqual(rc_hex, 1)
        self.assertIn("branch or tag name", err_hex)

        # Untracked file absent from reviewed commit
        untracked = self.pkg / "untracked.py"
        untracked.write_text("Z = 1\n", encoding="utf-8")
        rc_un, _, err_un, _ = self._sign(overrides={"--runner": str(untracked)}, name="untracked")
        self.assertEqual(rc_un, 1)
        self.assertIn("is not in reviewed commit", err_un)

        # Unparseable Python syntax
        untracked.write_text("def broken(:\n", encoding="utf-8")
        rc_syn, _, err_syn, _ = self._sign(overrides={"--runner": str(untracked)}, name="syntax_err")
        self.assertEqual(rc_syn, 1)
        self.assertIn("cannot parse runner code", err_syn)

    # --- 3. Separation of duties (reviewer != author) & required flags ---

    def test_reviewer_equals_author_rejected_case_insensitive(self) -> None:
        for reviewer in ("alice", "ALICE", "  Alice  "):
            rc, _, err, out_path = self._sign(overrides={"--reviewer": reviewer}, name="self_review")
            self.assertEqual(rc, 1)
            self.assertIn("must not be the code author", err)
            self.assertNotIn("Traceback", err)
            self.assertFalse(out_path.exists())

    def test_missing_required_flags_block_signing(self) -> None:
        required = (
            "--out",
            "--runner",
            "--smoke-artifact",
            "--truncation-audit",
            "--grader-control",
            "--design",
            "--reader-schedule",
            "--code-author",
            "--reviewer",
            "--reviewed-commit",
            "--review-record",
            "--stage-counts",
            "--signed-by",
        )
        for flag in required:
            rc, _, err, out_path = self._sign(drop=(flag,), name="drop_" + flag.lstrip("-"))
            self.assertEqual(rc, 1, f"{flag} should have blocked")
            self.assertIn(flag, err)
            if flag != "--out":
                self.assertFalse(out_path.exists())

        # Missing smoke artifact on disk
        rc_sm, _, err_sm, out_sm = self._sign(
            overrides={"--smoke-artifact": str(self.root / "nope.json")}, name="missing_smoke"
        )
        self.assertEqual(rc_sm, 1)
        self.assertIn("does not exist on disk", err_sm)
        self.assertFalse(out_sm.exists())

    # --- 4. Stage counts validation ---

    def test_stage_counts_validation(self) -> None:
        bad_cases: list[tuple[str, Any, str]] = [
            ("all_errored", {"worker": {"ran": 2, "errors": 0}, "critic": {"ran": 5, "errors": 5}}, "had 5 error(s)"),
            ("partial_errors", {"critic": {"ran": 10, "errors": 1}}, "had 1 error(s)"),
            ("never_ran", {"worker": {"ran": 2, "errors": 0}, "mentor": {"ran": 0, "errors": 0}}, "never ran"),
            ("empty_dict", {}, "non-empty JSON object"),
            ("list_val", [], "non-empty JSON object"),
            ("malformed_json", "{not-json", "unreadable"),
            ("missing_errors_key", {"w": {"ran": 1}}, "whole-number"),
            ("bool_ran", {"w": {"ran": True, "errors": 0}}, "whole-number"),
            ("str_ran", {"w": {"ran": "2", "errors": 0}}, "whole-number"),
            ("neg_errors", {"w": {"ran": 2, "errors": -1}}, "whole-number"),
        ]
        for label, payload, expected_msg in bad_cases:
            p = self.root / f"stages_{label}.json"
            p.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
            rc, _, err, out_path = self._sign(overrides={"--stage-counts": str(p)}, name=f"st_{label}")
            self.assertEqual(rc, 1, f"case {label} should fail")
            self.assertIn(expected_msg, err, f"case {label}: {err}")
            self.assertFalse(out_path.exists())

    # --- 5. Live server idle probe & health command ---

    def test_live_endpoint_json_idle_and_busy_and_allow_busy(self) -> None:
        # Idle JSON server passes and derives server_snapshot if omitted
        idle_payload = json.dumps({"live": {"slots": {"active": 0}}, "queue_depth": 0, "watcher_held": True}).encode()
        with _MockServer(idle_payload) as url:
            rc, _, err, receipt_path = self._sign(
                overrides={"--endpoint": url},
                drop=("--server-snapshot",),
                name="ep_idle",
            )
            self.assertEqual(rc, 0, err)
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertTrue(data["endpoint_probe"]["ok"])
            self.assertEqual(data["endpoint_probe"]["busy"], {})
            self.assertIn(url, data["server_snapshot"])
            self.assertEqual(self._run_cli(["--verify", str(receipt_path)])[0], 0)

        # Busy JSON server fails closed
        busy_payload = json.dumps({"live": {"slots": {"active": 2}}, "queue_depth": 1}).encode()
        with _MockServer(busy_payload) as url:
            rc_b, _, err_b, out_b = self._sign(overrides={"--endpoint": url}, name="ep_busy")
            self.assertEqual(rc_b, 1)
            self.assertIn("NOT idle", err_b)
            self.assertFalse(out_b.exists())

            # Explicitly passing --allow-busy succeeds and verifies
            rc_ab, _, err_ab, out_ab = self._sign(
                overrides={"--endpoint": url},
                extra_args=["--allow-busy"],
                name="ep_allow_busy",
            )
            self.assertEqual(rc_ab, 0, err_ab)
            self.assertEqual(self._run_cli(["--verify", str(out_ab)])[0], 0)

    def test_live_endpoint_watcher_held_false_blocks_unless_allow_busy(self) -> None:
        payload = json.dumps({"active": 0, "watcher_held": False}).encode()
        with _MockServer(payload) as url:
            rc, _, err, out_path = self._sign(overrides={"--endpoint": url}, name="ep_watcher")
            self.assertEqual(rc, 1)
            self.assertIn("watcher_held=False", err)
            self.assertFalse(out_path.exists())

            rc_ok, _, err_ok, out_ok = self._sign(
                overrides={"--endpoint": url},
                extra_args=["--allow-busy"],
                name="ep_watcher_allowed",
            )
            self.assertEqual(rc_ok, 0, err_ok)
            self.assertEqual(self._run_cli(["--verify", str(out_ok)])[0], 0)

    def test_live_endpoint_prometheus_idle_busy_and_http_error(self) -> None:
        prom_idle = b"# HELP vllm running\nvllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
        with _MockServer(prom_idle, content_type="text/plain") as url:
            rc, _, err, receipt_path = self._sign(overrides={"--endpoint": url}, name="prom_idle")
            self.assertEqual(rc, 0, err)
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(data["endpoint_probe"]["kind"], "text")
            self.assertEqual(data["endpoint_probe"]["activity"]["vllm:num_requests_running"], 0.0)

        prom_busy = b'vllm:num_requests_running{model="test"} 3\nvllm:num_requests_waiting 1\n'
        with _MockServer(prom_busy, content_type="text/plain") as url:
            rc_b, _, err_b, _ = self._sign(overrides={"--endpoint": url}, name="prom_busy")
            self.assertEqual(rc_b, 1)
            self.assertIn("NOT idle", err_b)

        with _MockServer(b"internal error", status=500, content_type="text/plain") as url:
            rc_500, _, err_500, _ = self._sign(overrides={"--endpoint": url}, name="ep_500")
            self.assertEqual(rc_500, 1)
            self.assertIn("--endpoint failed", err_500)

    def test_health_cmd_pass_and_fail(self) -> None:
        rc_ok, _, err_ok, receipt_path = self._sign(
            overrides={"--health-cmd": "echo GREEN"},
            drop=("--server-snapshot",),
            name="hc_ok",
        )
        self.assertEqual(rc_ok, 0, err_ok)
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertTrue(data["health_check"]["ok"])
        self.assertIn("GREEN", data["server_snapshot"])

        rc_fail, _, err_fail, out_fail = self._sign(overrides={"--health-cmd": "exit 2"}, name="hc_fail")
        self.assertEqual(rc_fail, 1)
        self.assertIn("--health-cmd failed", err_fail)
        self.assertFalse(out_fail.exists())

    # --- 6. Receipt expiry, tamper detection & --verify exit codes ---

    def test_verify_expiry_and_clock_skew(self) -> None:
        rc, _, err, receipt_path = self._sign(name="expiry_base")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._run_cli(["--verify", str(receipt_path), "--max-age-hours", "12"])[0], 0)

        # Stale receipt (24h old > 12h limit)
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        data["created_at_utc"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=24)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        stale_path = self.root / "stale.json"
        stale_path.write_text(json.dumps(data), encoding="utf-8")

        rc_stale, _, err_stale = self._run_cli(["--verify", str(stale_path), "--max-age-hours", "12"])
        self.assertEqual(rc_stale, 1)
        self.assertIn("receipt is stale", err_stale)

        # --max-age-hours 0 disables expiry check
        rc_no_exp, _, err_no_exp = self._run_cli(["--verify", str(stale_path), "--max-age-hours", "0"])
        self.assertEqual(rc_no_exp, 0, err_no_exp)

        # Future timestamp (> 15m ahead) rejected
        data["created_at_utc"] = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=2)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        future_path = self.root / "future.json"
        future_path.write_text(json.dumps(data), encoding="utf-8")
        rc_fut, _, err_fut = self._run_cli(["--verify", str(future_path)])
        self.assertEqual(rc_fut, 1)
        self.assertIn("in the future", err_fut)

    def test_verify_tamper_detection_and_exit_codes(self) -> None:
        rc, _, err, receipt_path = self._sign(name="tamper_base")
        self.assertEqual(rc, 0, err)
        base_data = json.loads(receipt_path.read_text(encoding="utf-8"))

        def verify_mutated(**changes: Any) -> tuple[int, str]:
            mut = {**base_data, **changes}
            p = self.root / "mutated.json"
            p.write_text(json.dumps(mut), encoding="utf-8")
            code, _, stderr = self._run_cli(["--verify", str(p)])
            return code, stderr

        # Missing / invalid / non-object JSON
        self.assertEqual(self._run_cli(["--verify", str(self.root / "missing.json")])[0], 1)
        bad_json = self.root / "bad.json"
        bad_json.write_text("{broken", encoding="utf-8")
        self.assertEqual(self._run_cli(["--verify", str(bad_json)])[0], 1)
        bad_json.write_text("[]", encoding="utf-8")
        self.assertEqual(self._run_cli(["--verify", str(bad_json)])[0], 1)

        # Outdated or malformed schema_version
        for bad_ver in (1, "2", None, True):
            code, stderr = verify_mutated(schema_version=bad_ver)
            self.assertEqual(code, 1, f"schema_version={bad_ver!r} should fail")
            self.assertIn("outdated schema", stderr)

        # Blank required string fields
        for field in ("reader_schedule", "truncation_audit", "grader_control", "design", "signed_by"):
            code, _ = verify_mutated(**{field: "   "})
            self.assertEqual(code, 1, f"blank {field} should fail")

        # Missing smoke artifact
        code, stderr = verify_mutated(smoke_artifacts=[str(self.root / "deleted_smoke.json")])
        self.assertEqual(code, 1)
        self.assertIn("smoke artifact missing", stderr)

        # Tampered runner_sha256
        wrong_hashes = {k: "0" * 64 for k in base_data["runner_sha256"]}
        for bad_hashes in ({}, ["x"], {"/nonexistent/file.py": "0" * 64}, wrong_hashes):
            code, _ = verify_mutated(runner_sha256=bad_hashes)
            self.assertEqual(code, 1)

        # Tampered code_review
        same_person = {"author": "alice", "reviewer": "Alice", "commit": self.sha, "record": "PR #1"}
        blank_rec = {"author": "alice", "reviewer": "bob", "commit": self.sha, "record": ""}
        for bad_rev in ({}, "bad", same_person, blank_rec):
            code, _ = verify_mutated(code_review=bad_rev)
            self.assertEqual(code, 1)

        # Tampered stage_counts
        for bad_sc in ({}, 0, False, {"critic": {"ran": 5, "errors": 5}}):
            code, _ = verify_mutated(stage_counts=bad_sc)
            self.assertEqual(code, 1)

        # Tampered endpoint_probe & health_check
        code, stderr = verify_mutated(endpoint_probe={"ok": False, "error": "timeout"})
        self.assertEqual(code, 1)
        self.assertIn("endpoint probe failed", stderr)

        code, stderr = verify_mutated(endpoint_probe={"ok": True, "busy": {"active": 1}}, allow_busy=False)
        self.assertEqual(code, 1)
        self.assertIn("endpoint was NOT idle", stderr)

        code, stderr = verify_mutated(endpoint_probe={"ok": True, "busy": {}, "watcher_held": False}, allow_busy=False)
        self.assertEqual(code, 1)
        self.assertIn("watcher_held=False", stderr)

        code, stderr = verify_mutated(health_check={"ok": False, "returncode": 1})
        self.assertEqual(code, 1)
        self.assertIn("health check failed", stderr)


if __name__ == "__main__":
    unittest.main()
