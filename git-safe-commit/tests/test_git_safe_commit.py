#!/usr/bin/env python3
"""Integration tests for git_safe_commit_push.sh."""
from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "git_safe_commit_push.sh"


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=check,
    )


class GitSafeCommitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="git_safe_test_")
        self.root = Path(self._tmp.name)
        self.bare = self.root / "remote.git"
        self.clone_a = self.root / "clone_a"
        self.clone_b = self.root / "clone_b"
        self.log_file = self.root / "git_safe.log"

        _git(self.root, "init", "--bare", "-b", "main", str(self.bare))
        _git(self.root, "clone", str(self.bare), str(self.clone_a))
        for repo in (self.clone_a,):
            _git(repo, "config", "user.name", "Agent A")
            _git(repo, "config", "user.email", "agent-a@example.invalid")

        # Seed initial commit on main
        (self.clone_a / "base.txt").write_text("base\n", encoding="utf-8")
        (self.clone_a / "shared.txt").write_text("original shared\n", encoding="utf-8")
        (self.clone_a / ".gitignore").write_text("*.ignored\n", encoding="utf-8")
        _git(self.clone_a, "add", "base.txt", "shared.txt", ".gitignore")
        _git(self.clone_a, "commit", "-m", "initial commit")
        _git(self.clone_a, "push", "-u", "origin", "main")

        _git(self.root, "clone", str(self.bare), str(self.clone_b))
        _git(self.clone_b, "config", "user.name", "Agent B")
        _git(self.clone_b, "config", "user.email", "agent-b@example.invalid")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_script(
        self,
        args: list[str],
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("GIT_SAFE_WORKSPACE", None)
        env["GIT_SAFE_LOG"] = str(self.log_file)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(SCRIPT), *args],
            cwd=str(cwd or self.clone_a),
            env=env,
            text=True,
            capture_output=True,
        )

    def test_pathspec_scoped_staging_ignores_unrelated_dirty_and_staged_files(self) -> None:
        # Unrelated tracked file staged in index AND modified further in worktree
        (self.clone_a / "shared.txt").write_text("staged by other session\n", encoding="utf-8")
        _git(self.clone_a, "add", "shared.txt")
        (self.clone_a / "shared.txt").write_text("staged + unstaged by other session\n", encoding="utf-8")
        # Unrelated untracked file
        (self.clone_a / "untracked_other.txt").write_text("do not capture\n", encoding="utf-8")

        # Owned files: one new untracked, one modified, one ignored, one vanished
        (self.clone_a / "owned_new.txt").write_text("brand new\n", encoding="utf-8")
        (self.clone_a / "base.txt").write_text("base updated\n", encoding="utf-8")
        (self.clone_a / "skip.ignored").write_text("ignored content\n", encoding="utf-8")

        res = self._run_script(
            ["scoped commit", "owned_new.txt", "base.txt", "skip.ignored", "vanished.txt"]
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nlog={self.log_file.read_text()}")

        # Verify remote HEAD contains ONLY owned_new.txt and base.txt
        files = _git(self.bare, "show", "--pretty=format:", "--name-only", "main").stdout.strip().splitlines()
        self.assertEqual(sorted(f for f in files if f), ["base.txt", "owned_new.txt"])

        # Verify unrelated staged change is STILL staged and worktree edits are untouched
        staged_diff = _git(self.clone_a, "diff", "--cached", "--", "shared.txt").stdout
        self.assertIn("+staged by other session", staged_diff)
        self.assertEqual(
            (self.clone_a / "shared.txt").read_text(encoding="utf-8"),
            "staged + unstaged by other session\n",
        )
        self.assertTrue((self.clone_a / "untracked_other.txt").exists())
        status = _git(self.clone_a, "status", "--porcelain").stdout
        self.assertIn("?? untracked_other.txt", status)

    def test_message_file_preserves_backticks_quotes_and_subshells(self) -> None:
        sentinel = self.root / "must_not_exist"
        prose = (
            "Fix `parser` quoting & don't evaluate $(touch "
            + str(sentinel)
            + ")\n\n"
            + 'Details: "double quotes", \'single quotes\', $HOME, and `uname -a`.\n'
        )
        msg_file = self.root / "commit_msg.txt"
        msg_file.write_text(prose, encoding="utf-8")
        (self.clone_a / "note.md").write_text("content\n", encoding="utf-8")

        res = self._run_script(["-F", str(msg_file), "note.md"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertFalse(sentinel.exists(), "Shell command inside -F commit message was executed!")

        recorded = _git(self.bare, "log", "-1", "--format=%B", "main").stdout
        self.assertEqual(recorded.strip(), prose.strip())

    def test_message_file_rejects_missing_and_blank_files(self) -> None:
        (self.clone_a / "note.md").write_text("x\n", encoding="utf-8")

        missing = self._run_script(["-F", str(self.root / "nope.txt"), "note.md"])
        self.assertEqual(missing.returncode, 1)
        self.assertIn("does not exist", missing.stderr)

        blank = self.root / "blank.txt"
        blank.write_text("   \n\t\n", encoding="utf-8")
        empty_res = self._run_script(["-F", str(blank), "note.md"])
        self.assertEqual(empty_res.returncode, 1)
        self.assertIn("empty", empty_res.stderr)

    def test_stale_mutex_recovery_and_active_lock_wait(self) -> None:
        lockdir = self.clone_a / ".git" / "agent_push.lock"
        lockdir.mkdir()
        stale_ts = time.time() - 400
        os.utime(lockdir, (stale_ts, stale_ts))

        (self.clone_a / "stale_test.txt").write_text("recovered\n", encoding="utf-8")
        res = self._run_script(["recover stale lock", "stale_test.txt"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertFalse(lockdir.exists(), "Lock dir should be removed on exit")
        self.assertIn("breaking stale push-lock", self.log_file.read_text(encoding="utf-8"))
        self.assertEqual(
            _git(self.bare, "show", "main:stale_test.txt").stdout,
            "recovered\n",
        )

        # Active (non-stale) lock held for ~0.8s: script must wait and then succeed
        lockdir.mkdir()
        (self.clone_a / "wait_test.txt").write_text("after wait\n", encoding="utf-8")

        def release_soon() -> None:
            time.sleep(0.8)
            try:
                lockdir.rmdir()
            except OSError:
                pass

        t = threading.Thread(target=release_soon)
        t.start()
        t0 = time.monotonic()
        res2 = self._run_script(["waited for lock", "wait_test.txt"])
        elapsed = time.monotonic() - t0
        t.join()

        self.assertEqual(res2.returncode, 0, msg=res2.stderr)
        self.assertGreaterEqual(elapsed, 0.5)
        self.assertFalse(lockdir.exists())
        self.assertEqual(_git(self.bare, "show", "main:wait_test.txt").stdout, "after wait\n")

    def test_non_fast_forward_pull_rebase_on_clean_tree(self) -> None:
        # Clone B pushes a concurrent commit to origin/main
        (self.clone_b / "from_b.txt").write_text("agent b work\n", encoding="utf-8")
        _git(self.clone_b, "add", "from_b.txt")
        _git(self.clone_b, "commit", "-m", "agent b commit")
        _git(self.clone_b, "push", "origin", "main")

        # Clone A (clean tree, behind origin) commits and pushes a disjoint file
        (self.clone_a / "from_a.txt").write_text("agent a work\n", encoding="utf-8")
        res = self._run_script(["agent a commit", "from_a.txt"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)

        # Remote main has both files in linear history (no merge commit)
        self.assertEqual(_git(self.bare, "show", "main:from_a.txt").stdout, "agent a work\n")
        self.assertEqual(_git(self.bare, "show", "main:from_b.txt").stdout, "agent b work\n")
        parents = _git(self.bare, "rev-list", "--parents", "-n", "1", "main").stdout.strip().split()
        self.assertEqual(len(parents), 2, f"Expected linear rebased commit, got {parents}")
        self.assertEqual(
            _git(self.clone_a, "rev-parse", "HEAD").stdout.strip(),
            _git(self.bare, "rev-parse", "main").stdout.strip(),
        )

    def test_dirty_tree_temporary_worktree_push_fallback(self) -> None:
        # Clone B advances remote main
        (self.clone_b / "remote_move.txt").write_text("moved\n", encoding="utf-8")
        _git(self.clone_b, "add", "remote_move.txt")
        _git(self.clone_b, "commit", "-m", "remote advance")
        _git(self.clone_b, "push", "origin", "main")

        # Clone A has an active dirty tracked file belonging to another session
        dirty_content = "uncommitted edit from concurrent session\n"
        (self.clone_a / "shared.txt").write_text(dirty_content, encoding="utf-8")

        # Agent A modifies its own file and runs git_safe_commit_push.sh
        (self.clone_a / "agent_a.txt").write_text("pushed via worktree\n", encoding="utf-8")
        res = self._run_script(["worktree fallback commit", "agent_a.txt"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("temporary detached worktree", res.stderr)
        self.assertIn("twin commit", res.stderr)

        # Remote has BOTH remote_move.txt and agent_a.txt, and NOT dirty shared.txt
        self.assertEqual(_git(self.bare, "show", "main:remote_move.txt").stdout, "moved\n")
        self.assertEqual(_git(self.bare, "show", "main:agent_a.txt").stdout, "pushed via worktree\n")
        self.assertEqual(_git(self.bare, "show", "main:shared.txt").stdout, "original shared\n")

        # Local working tree dirty file is completely preserved
        self.assertEqual((self.clone_a / "shared.txt").read_text(encoding="utf-8"), dirty_content)

        # Temporary worktree was cleaned up
        wt_lines = [l for l in _git(self.clone_a, "worktree", "list").stdout.splitlines() if l.strip()]
        self.assertEqual(len(wt_lines), 1, f"Leftover worktree detected: {wt_lines}")

        # Later clean-window pull --rebase drops the twin cleanly
        _git(self.clone_a, "checkout", "--", "shared.txt")
        _git(self.clone_a, "pull", "--rebase", "origin", "main")
        self.assertEqual(
            _git(self.clone_a, "rev-parse", "HEAD").stdout.strip(),
            _git(self.bare, "rev-parse", "main").stdout.strip(),
        )

    def test_dirty_tree_conflict_defers_cleanly_without_touching_worktree(self) -> None:
        # Clone B edits base.txt on remote
        (self.clone_b / "base.txt").write_text("remote line\n", encoding="utf-8")
        _git(self.clone_b, "add", "base.txt")
        _git(self.clone_b, "commit", "-m", "remote edit base")
        _git(self.clone_b, "push", "origin", "main")

        # Clone A has dirty unrelated file AND conflicting edit to base.txt
        (self.clone_a / "shared.txt").write_text("dirty other work\n", encoding="utf-8")
        (self.clone_a / "base.txt").write_text("conflicting local line\n", encoding="utf-8")

        res = self._run_script(["conflicting commit", "base.txt"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("PUSH DEFERRED", res.stderr)
        self.assertEqual((self.clone_a / "shared.txt").read_text(encoding="utf-8"), "dirty other work\n")
        self.assertEqual(_git(self.bare, "show", "main:base.txt").stdout, "remote line\n")
        wt_lines = [l for l in _git(self.clone_a, "worktree", "list").stdout.splitlines() if l.strip()]
        self.assertEqual(len(wt_lines), 1)

    def test_subdirectory_invocation_resolves_toplevel_automatically(self) -> None:
        subdir = self.clone_a / "docs" / "notes"
        subdir.mkdir(parents=True)
        (subdir / "item.md").write_text("hello from subdir\n", encoding="utf-8")

        res = self._run_script(["commit from subdir", "item.md"], cwd=subdir)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(_git(self.bare, "show", "main:docs/notes/item.md").stdout, "hello from subdir\n")

    def test_script_is_executable(self) -> None:
        mode = SCRIPT.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR, "git_safe_commit_push.sh must be executable")


if __name__ == "__main__":
    unittest.main()
