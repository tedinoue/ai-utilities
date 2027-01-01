#!/usr/bin/env python3
"""Unit and integration tests for safe_db_copy.py."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import safe_db_copy  # noqa: E402

SCRIPT = ROOT / "safe_db_copy.py"


def _make_wal_db(path: Path, initial_rows: int = 50, payload_bytes: int = 1024) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        payload = "x" * payload_bytes
        conn.executemany(
            "INSERT INTO items (id, body) VALUES (?, ?)",
            [(i, f"{i}:{payload}") for i in range(1, initial_rows + 1)],
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


class SafeDbCopyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="safe_db_copy_test_")
        self.root = Path(self._tmp.name)
        self.src_db = self.root / "source.db"
        self.scratch = self.root / "scratch"
        _make_wal_db(self.src_db, initial_rows=60, payload_bytes=2048)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_online_backup_captures_uncheckpointed_wal_and_isolates_uncommitted_tx(self) -> None:
        # Disable autocheckpoint and write committed rows strictly into -wal
        writer = sqlite3.connect(str(self.src_db))
        uncommitted = sqlite3.connect(str(self.src_db))
        try:
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.executemany(
                "INSERT INTO items (id, body) VALUES (?, ?)",
                [(1000 + i, f"wal_row_{i}_" + ("w" * 512)) for i in range(25)],
            )
            writer.commit()

            wal_path = Path(str(self.src_db) + "-wal")
            self.assertTrue(wal_path.exists() and wal_path.stat().st_size > 0, "Expected non-empty -wal file")

            # Prove a raw copy of only the base .db file misses the uncheckpointed WAL rows
            raw_only = self.root / "raw_only.db"
            shutil.copy2(self.src_db, raw_only)
            rconn = sqlite3.connect(str(raw_only))
            try:
                raw_count = rconn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            finally:
                rconn.close()
            self.assertEqual(raw_count, 60)

            # Open an uncommitted transaction on another connection
            uncommitted.execute("BEGIN IMMEDIATE")
            uncommitted.execute("INSERT INTO items (id, body) VALUES (999999, 'dirty_uncommitted')")

            res = safe_db_copy.safe_copy(
                src_path=str(self.src_db),
                scratch_dir=str(self.scratch),
                label="wal-check",
                floor_gb=0.0,
                max_scratch_gb=1.0,
            )
            self.assertTrue(res["ok"], msg=res)
            dst = Path(res["path"])
            self.assertTrue(dst.is_file())

            dconn = sqlite3.connect(str(dst))
            try:
                integrity = dconn.execute("PRAGMA integrity_check").fetchone()[0]
                self.assertEqual(integrity, "ok")
                total_rows = dconn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
                self.assertEqual(total_rows, 85, "Online backup must include all committed WAL frames")
                dirty = dconn.execute("SELECT COUNT(*) FROM items WHERE id = 999999").fetchone()[0]
                self.assertEqual(dirty, 0, "Online backup must exclude uncommitted writes")
            finally:
                dconn.close()
        finally:
            uncommitted.rollback()
            uncommitted.close()
            writer.close()

    def test_free_space_floor_enforcement(self) -> None:
        needed_gb = safe_db_copy.source_needed_bytes(str(self.src_db)) / safe_db_copy.GIB

        # Simulated free space below floor + needed -> refused without writing any copy
        refused = safe_db_copy.safe_copy(
            src_path=str(self.src_db),
            scratch_dir=str(self.scratch),
            floor_gb=12.0,
            max_scratch_gb=4.0,
            simulate_free_gb=12.0 - 0.0001,
        )
        self.assertFalse(refused["ok"])
        self.assertEqual(refused["error"], "free_space_floor")
        self.assertEqual(
            [p.name for p in self.scratch.iterdir() if p.name != safe_db_copy.LOCK_NAME],
            [],
        )

        # Simulated free space comfortably above floor + needed -> succeeds
        allowed = safe_db_copy.safe_copy(
            src_path=str(self.src_db),
            scratch_dir=str(self.scratch),
            floor_gb=12.0,
            max_scratch_gb=4.0,
            simulate_free_gb=12.0 + needed_gb + 0.01,
        )
        self.assertTrue(allowed["ok"], msg=allowed)
        self.assertTrue(Path(allowed["path"]).is_file())

    def test_max_scratch_cap_enforcement(self) -> None:
        needed = safe_db_copy.source_needed_bytes(str(self.src_db))
        # Allow 1 copy, disallow a 2nd copy
        cap_gb = (needed * 1.5) / safe_db_copy.GIB

        r1 = safe_db_copy.safe_copy(
            src_path=str(self.src_db),
            scratch_dir=str(self.scratch),
            label="first",
            floor_gb=0.0,
            max_scratch_gb=cap_gb,
        )
        self.assertTrue(r1["ok"], msg=r1)

        r2 = safe_db_copy.safe_copy(
            src_path=str(self.src_db),
            scratch_dir=str(self.scratch),
            label="second",
            floor_gb=0.0,
            max_scratch_gb=cap_gb,
        )
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["error"], "scratch_cap")

        remaining = [p.name for p in self.scratch.iterdir() if p.name != safe_db_copy.LOCK_NAME]
        self.assertEqual(remaining, [Path(r1["path"]).name])

    def test_ttl_expiry_sweeps_expired_bases_sidecars_and_orphans(self) -> None:
        self.scratch.mkdir(parents=True, exist_ok=True)
        now = time.time()
        old_ts = now - (120 * 60)  # 120 min old

        # Expired base DB + all sidecars (give sidecars fresh mtimes to verify they follow base)
        old_base = self.scratch / "expired_copy.db"
        old_base.write_bytes(b"old-db")
        os.utime(old_base, (old_ts, old_ts))
        for suf in ("-wal", "-shm", "-journal"):
            sc = self.scratch / f"expired_copy.db{suf}"
            sc.write_bytes(b"sidecar")

        # Orphaned sidecars with no base file, older than TTL
        orphan_wal = self.scratch / "orphan.db-wal"
        orphan_shm = self.scratch / "orphan.db-shm"
        orphan_wal.write_bytes(b"orphan-wal")
        orphan_shm.write_bytes(b"orphan-shm")
        os.utime(orphan_wal, (old_ts, old_ts))
        os.utime(orphan_shm, (old_ts, old_ts))

        # Fresh copy + sidecars must be preserved
        fresh_base = self.scratch / "fresh_copy.db"
        fresh_wal = self.scratch / "fresh_copy.db-wal"
        fresh_shm = self.scratch / "fresh_copy.db-shm"
        fresh_base.write_bytes(b"fresh-db")
        fresh_wal.write_bytes(b"fresh-wal")
        fresh_shm.write_bytes(b"fresh-shm")

        res = safe_db_copy.safe_copy(
            src_path=str(self.src_db),
            scratch_dir=str(self.scratch),
            label="new",
            floor_gb=0.0,
            max_scratch_gb=1.0,
            ttl_min=60.0,
        )
        self.assertTrue(res["ok"], msg=res)
        self.assertEqual(res["swept_files"], 6)  # old base + 3 sidecars + 2 orphans

        self.assertFalse(old_base.exists())
        for suf in ("-wal", "-shm", "-journal"):
            self.assertFalse((self.scratch / f"expired_copy.db{suf}").exists())
        self.assertFalse(orphan_wal.exists())
        self.assertFalse(orphan_shm.exists())

        self.assertTrue(fresh_base.exists())
        self.assertTrue(fresh_wal.exists())
        self.assertTrue(fresh_shm.exists())

    def test_cleanup_refuses_outside_paths_and_lockfile(self) -> None:
        outside = self.root / "precious.db"
        outside.write_bytes(b"do not delete")
        self.scratch.mkdir(parents=True, exist_ok=True)
        lock_file = self.scratch / safe_db_copy.LOCK_NAME

        res = safe_db_copy.cleanup(
            paths=[str(outside), str(lock_file)],
            scratch_dir=str(self.scratch),
        )
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["refused"]), 2)
        self.assertTrue(outside.exists())

    def test_concurrent_flock_serialization_blocks_and_enforces_cap(self) -> None:
        # Part 1: Explicit lock contention — subprocess must wait until flock is released
        self.scratch.mkdir(parents=True, exist_ok=True)
        lock_path = self.scratch / safe_db_copy.LOCK_NAME
        with open(lock_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(SCRIPT),
                    "copy",
                    "--src",
                    str(self.src_db),
                    "--scratch-dir",
                    str(self.scratch),
                    "--floor-gb",
                    "0",
                    "--max-scratch-gb",
                    "1",
                    "--json",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                time.sleep(0.35)
                self.assertIsNone(proc.poll(), "Subprocess should remain blocked while flock is held")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

            out, err = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, msg=err)
            payload = json.loads(out)
            self.assertTrue(payload["ok"])

        # Clean scratch before Part 2
        safe_db_copy.cleanup(scratch_dir=str(self.scratch), all_files=True)

        # Part 2: 4 concurrent processes racing against a 2-copy scratch cap
        needed = safe_db_copy.source_needed_bytes(str(self.src_db))
        cap_gb = (needed * 2.5) / safe_db_copy.GIB
        procs: list[subprocess.Popen[str]] = []
        for i in range(4):
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "copy",
                        "--src",
                        str(self.src_db),
                        "--scratch-dir",
                        str(self.scratch),
                        "--label",
                        f"worker-{i}",
                        "--floor-gb",
                        "0",
                        "--max-scratch-gb",
                        f"{cap_gb:.9f}",
                        "--json",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )

        results = []
        for p in procs:
            out, err = p.communicate(timeout=15)
            results.append((p.returncode, json.loads(out), err))

        ok_results = [r for rc, r, _ in results if rc == 0 and r["ok"]]
        cap_refusals = [r for rc, r, _ in results if rc == 2 and r.get("error") == "scratch_cap"]
        self.assertEqual(len(ok_results), 2, msg=f"Expected exactly 2 copies under cap; got {results}")
        self.assertEqual(len(cap_refusals), 2, msg=f"Expected exactly 2 cap refusals; got {results}")

        used_bytes, _ = safe_db_copy.scratch_usage(str(self.scratch))
        self.assertLessEqual(used_bytes, int(cap_gb * safe_db_copy.GIB))

        for r in ok_results:
            conn = sqlite3.connect(r["path"])
            try:
                self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                conn.close()

    def test_cli_requires_src_and_default_scratch_env(self) -> None:
        # Calling `copy` without --src must fail (no hardcoded private default)
        res = subprocess.run(
            [sys.executable, str(SCRIPT), "copy"],
            text=True,
            capture_output=True,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("--src", res.stderr)

        # Verify default_scratch_dir() honors SAFE_DB_SCRATCH_DIR -> TMPDIR -> /tmp
        old_override = os.environ.pop("SAFE_DB_SCRATCH_DIR", None)
        old_tmp = os.environ.get("TMPDIR")
        try:
            os.environ["TMPDIR"] = "/custom/tmp"
            self.assertEqual(safe_db_copy.default_scratch_dir(), "/custom/tmp/safe-db-copy")
            os.environ.pop("TMPDIR", None)
            self.assertEqual(safe_db_copy.default_scratch_dir(), "/tmp/safe-db-copy")
            os.environ["SAFE_DB_SCRATCH_DIR"] = "/explicit/scratch"
            self.assertEqual(safe_db_copy.default_scratch_dir(), "/explicit/scratch")
        finally:
            os.environ.pop("SAFE_DB_SCRATCH_DIR", None)
            if old_override is not None:
                os.environ["SAFE_DB_SCRATCH_DIR"] = old_override
            if old_tmp is not None:
                os.environ["TMPDIR"] = old_tmp
            else:
                os.environ.pop("TMPDIR", None)

        # Status subcommand returns valid JSON
        st = subprocess.run(
            [sys.executable, str(SCRIPT), "status", "--scratch-dir", str(self.scratch)],
            text=True,
            capture_output=True,
            check=True,
        )
        st_obj = json.loads(st.stdout)
        self.assertEqual(Path(st_obj["scratch_dir"]), self.scratch.resolve())


if __name__ == "__main__":
    unittest.main()
