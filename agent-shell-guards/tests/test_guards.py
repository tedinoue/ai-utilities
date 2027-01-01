#!/usr/bin/env python3
"""Unit and integration tests for agent-shell-guards.

Run from the `agent-shell-guards/` directory:
    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAFERUN = os.path.join(ROOT, "saferun.py")
QUOTING_GUARD = os.path.join(ROOT, "bash_quoting_guard.py")
SSH_GUARD = os.path.join(ROOT, "ssh_payload_guard.py")
GIT_GUARD = os.path.join(ROOT, "git_destructive_guard.py")
FILE_GUARD = os.path.join(ROOT, "protected_file_guard.py")


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "AGENT_GUARD_LOG",
        "GIT_GUARD_PROTECTED_DIRS",
        "PROTECTED_FILES_LIST",
        "PROTECTED_FILES_ROOT",
        "PROTECTED_FILES_UNLOCK_MARKER",
        "PROTECTED_FILES_MARKER_DIR",
        "PROTECTED_FILE_EDIT_OK",
        "AGENT_SESSION_ID",
        "CLAUDE_CODE_SESSION_ID",
    ):
        env.pop(key, None)
    if extra:
        env.update(extra)
    return env


def _run_hook(
    hook_path: str,
    payload: object,
    env: dict[str, str] | None = None,
    raw_stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    text = raw_stdin if raw_stdin is not None else json.dumps(payload)
    return subprocess.run(
        [sys.executable, hook_path],
        input=text,
        capture_output=True,
        text=True,
        env=_clean_env(env),
        timeout=15,
    )


class TestSaferun(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="saferun-test-")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _echo_argv(
        self, args: list[str], stdin_bytes: bytes | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        cmd = [
            sys.executable,
            SAFERUN,
            sys.executable,
            "-c",
            "import json, sys; print(json.dumps(sys.argv[1:]))",
            *args,
        ]
        return subprocess.run(
            cmd, input=stdin_bytes, capture_output=True, env=_clean_env(), timeout=15
        )

    def test_at_file_preserves_shell_metacharacters(self) -> None:
        prose = "Fix `foo.py` & $(uname -a)\nLine 2: 'single' \"double\" $HOME *\n"
        msg_path = os.path.join(self.tmp, "msg.txt")
        with open(msg_path, "w", encoding="utf-8") as fh:
            fh.write(prose)

        res = self._echo_argv(["--msg", f"@{msg_path}"])
        self.assertEqual(res.returncode, 0, res.stderr.decode("utf-8", "replace"))
        got = json.loads(res.stdout.decode("utf-8"))
        self.assertEqual(got, ["--msg", prose.rstrip("\n")])

    def test_double_at_escape(self) -> None:
        res = self._echo_argv(["@@handle", "@@file.txt", "@"])
        self.assertEqual(res.returncode, 0)
        self.assertEqual(json.loads(res.stdout.decode("utf-8")), ["@handle", "@file.txt", "@"])

    def test_at_stdin_substitution(self) -> None:
        payload = b"body with `backticks` and 'quotes'\n"
        res = self._echo_argv(["--body", "@-"], stdin_bytes=payload)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(
            json.loads(res.stdout.decode("utf-8")),
            ["--body", "body with `backticks` and 'quotes'"],
        )

    def test_refuses_no_arguments(self) -> None:
        res = subprocess.run(
            [sys.executable, SAFERUN], capture_output=True, text=True, env=_clean_env()
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("saferun", res.stderr)

    def test_refuses_missing_file(self) -> None:
        res = self._echo_argv([f"@{os.path.join(self.tmp, 'missing.txt')}"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("cannot read", res.stderr.decode("utf-8"))

    def test_refuses_duplicate_stdin(self) -> None:
        res = self._echo_argv(["@-", "@-"], stdin_bytes=b"hello\n")
        self.assertEqual(res.returncode, 2)
        self.assertIn("used twice", res.stderr.decode("utf-8"))

    def test_refuses_binary_file(self) -> None:
        bad = os.path.join(self.tmp, "bin.dat")
        with open(bad, "wb") as fh:
            fh.write(b"\xff\xfe\x80\x81")
        res = self._echo_argv([f"@{bad}"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("not decodable text", res.stderr.decode("utf-8"))

    def test_refuses_binary_stdin(self) -> None:
        res = self._echo_argv(["@-"], stdin_bytes=b"\xff\xfe\x80")
        self.assertEqual(res.returncode, 2)
        self.assertIn("not decodable text", res.stderr.decode("utf-8"))

    def test_refuses_embedded_nul_in_file(self) -> None:
        nul_file = os.path.join(self.tmp, "nul.txt")
        with open(nul_file, "wb") as fh:
            fh.write(b"hello\x00world\n")
        res = self._echo_argv([f"@{nul_file}"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("NUL byte", res.stderr.decode("utf-8"))

    def test_refuses_embedded_nul_in_stdin(self) -> None:
        res = self._echo_argv(["@-"], stdin_bytes=b"abc\x00def")
        self.assertEqual(res.returncode, 2)
        self.assertIn("NUL byte", res.stderr.decode("utf-8"))

    def test_missing_command_returns_127(self) -> None:
        res = subprocess.run(
            [sys.executable, SAFERUN, "/nonexistent/binary/agent-guard-test"],
            capture_output=True,
            text=True,
            env=_clean_env(),
        )
        self.assertEqual(res.returncode, 127)
        self.assertIn("cannot exec", res.stderr)


class TestBashQuotingGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="quoting-test-")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _check(self, cmd: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return _run_hook(
            QUOTING_GUARD,
            {"tool_name": "Bash", "tool_input": {"command": cmd}},
            env=env,
        )

    def test_blocks_unescaped_backticks_in_double_quotes(self) -> None:
        cases = [
            'git commit -m "fix `parser.py` edge case"',
            'echo "value is `id`"',
            "cat > /tmp/m <<'EOF'\nprose with `backticks` and \"unmatched\nEOF\n"
            'git commit -m "still catches `bad` after heredoc"',
            'cat > /tmp/m <<"END"\n`safe`\nEND\necho "bad `cmd`"',
            "cat > /tmp/m <<-'EOF'\n\t`safe`\n\tEOF\necho \"bad `cmd`\"",
        ]
        for cmd in cases:
            with self.subTest(cmd=cmd):
                res = self._check(cmd)
                self.assertEqual(res.returncode, 2, f"expected deny for {cmd!r}")
                self.assertIn("bash_quoting_guard", res.stderr)

    def test_allows_safe_forms_and_unmodeled_fail_open(self) -> None:
        cases = [
            "echo 'single quoted `backticks` are safe'",
            r'echo "escaped \`backticks\` are safe"',
            "cat > /tmp/m <<'EOF'\n`backticks` and \"stray quote\nEOF",
            'cat > /tmp/m <<"EOF"\n`backticks`\nEOF',
            "cat > /tmp/m <<EOF\n`expanding heredoc fails open`\nEOF",
            'echo "$(date) and `cmd` fail open when $( is present"',
            'git commit -m "plain commit message"',
            "",
        ]
        for cmd in cases:
            with self.subTest(cmd=cmd):
                res = self._check(cmd)
                self.assertEqual(res.returncode, 0, f"expected allow for {cmd!r}: {res.stderr}")

    def test_non_bash_and_malformed_inputs_fail_open(self) -> None:
        res = _run_hook(
            QUOTING_GUARD,
            {"tool_name": "Write", "tool_input": {"command": 'echo "`id`"'}},
        )
        self.assertEqual(res.returncode, 0)
        for bad in ("not json", "", "null", "[]", "42", '"hello"'):
            with self.subTest(bad=bad):
                res = _run_hook(QUOTING_GUARD, None, raw_stdin=bad)
                self.assertEqual(res.returncode, 0)

    def test_optional_audit_log(self) -> None:
        log_path = os.path.join(self.tmp, "audit.jsonl")
        # Disabled by default
        res = self._check('echo "`id`"')
        self.assertEqual(res.returncode, 2)
        self.assertFalse(os.path.exists(log_path))

        # Enabled via AGENT_GUARD_LOG
        res = self._check('echo "`id`"', env={"AGENT_GUARD_LOG": log_path})
        self.assertEqual(res.returncode, 2)
        with open(log_path, encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["guard"], "bash_quoting_guard")
        self.assertEqual(lines[0]["verdict"], "deny")
        self.assertIn("ts", lines[0])


class TestSSHPayloadGuard(unittest.TestCase):
    def _check(self, cmd: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return _run_hook(
            SSH_GUARD,
            {"tool_name": "Bash", "tool_input": {"command": cmd}},
            env=env,
        )

    def test_denies_broken_remote_heredocs_and_self_killing_pkill(self) -> None:
        deny_cases = [
            "ssh app-host 'python3 - <<EOF\nprint(\"I'm\")\nEOF'",
            "ssh app-host 'cat > script.py <<\"EOF\"\n\"\"\"line's text\"\"\"\nEOF'",
            "ssh app-host \\\n 'python3 - <<EOF\nprint(\"I'm\")\nEOF'",
            "timeout 30 ssh -o ConnectTimeout=5 app-host 'python3 - <<EOF\nprint(\"I'm\")\nEOF'",
            "ssh app-host 'python3 -W ignore - <<EOF\nprint(\"I'm\")\nEOF'",
            "ssh app-host 'pkill -f \"server.py --port 8080\"; sleep 2; pgrep -f server.py || echo down'",
            "ssh app-host 'pkill -f \"venv/bin/python worker.py\"; cd /srv'",
            "ssh -p 22 app-host 'pkill -9 -f run.py && echo stopped'",
            "ssh app-host 'true && pkill -f run.py'",
            "ssh app-host 'pkill -f run.py | cat'",
            "ssh app-host 'x=$(pkill -f run.py)'",
            "ssh app-host 'pkill --full run.py; ls'",
            "ssh app-host 'pkill -f run.py 2>/dev/null; ls'",
            "ssh -p 22 app-host 'pkill -9 -f run.py'",
            "ssh app-host 'echo x; pkill -f run.py'",
            "ssh app-host 'echo x\npkill -f run.py'",
            "ssh app-host 'pkill -f run.py 2>/dev/null'",
            "ssh app-host 'trap \"echo bye\" EXIT; pkill -f run.py'",
            "ssh app-host '/usr/bin/pkill -f run.py'",
            "if ssh app-host 'pkill -f run.py; ls'; then echo y; fi",
            "timeout -k 5 30 ssh app-host 'pkill -f run.py; ls'",
            'ssh app-host "pkill -f $P; ls"',
            "ssh app-host 'bash -c \"pkill -f x\"; ls'",
            "ssh app-host 'pkill --signal TERM -f x; ls'",
            "gtimeout 30 ssh app-host 'pkill -f x; ls'",
            "timeout --signal KILL 30 ssh app-host 'pkill -f x; ls'",
            "ssh app-host -- 'pkill -f x; ls'",
            # Override missing a reason must still deny
            "ssh app-host 'pkill -f run.py; ls' # ssh-check: off",
        ]
        if sys.version_info >= (3, 12):
            deny_cases.extend(
                [
                    "ssh app-host '/opt/venv/bin/python - <<EOF 2>&1 | grep -v warn\n"
                    'x = f"a_{m.replace(\\"@\\",\\"_\\")}"\nEOF\'',
                    "ssh app-host '/opt/venv/bin/python - <<\"PY\"\n"
                    'x = f"l{r[\\"line\\"]}"\nPY\'',
                    "ssh app-host 'python3 <<EOF\n"
                    'x = f"l{r[\\"line\\"]}"\nEOF\'',
                    "ssh app-host 'python3 - 2>&1 <<EOF\n"
                    'x = f"l{r[\\"line\\"]}"\nEOF\'',
                ]
            )
        for cmd in deny_cases:
            with self.subTest(cmd=cmd[:90]):
                res = self._check(cmd)
                self.assertEqual(res.returncode, 2, f"expected deny for {cmd!r}")

    def test_allows_safe_ssh_forms_and_negative_controls(self) -> None:
        allow_cases = [
            "ssh app-host 'cd /srv/app && python3 -' <<'PY'\nprint(f\"{x['k']}\")\ns = \"it's\"\nPY",
            "ssh app-host '/opt/venv/bin/python -' <<'EOF' 2>&1 | grep -v warn\nimport json\nEOF",
            "ssh app-host bash -s <<'EOF'\npkill -f run.py; echo done\nEOF",
            "ssh app-host 'cat > /tmp/f.py' <<'EOF'\nprint('hi')\nEOF",
            "ssh app-host 'pkill -f \"[s]erver.py --port 8080\"; pgrep -f \"[s]erver\" || echo down'",
            "ssh app-host 'pkill -f \"[s]erver.py\" 2>/dev/null; sleep 1; ls'",
            "ssh app-host 'cd /srv\npkill -f \"[r]un.py\"\nls'",
            "ssh app-host 'pkill -f \"[r]un.py\" -u app; ls'",
            "ssh app-host 'pkill -f \"^/opt/venv/bin/python server.py\"; sleep 1; ls'",
            "ssh app-host 'pkill server; kill 1234'",
            "ssh app-host 'cd /srv; exec pkill -f run.py'",
            "ssh app-host 'pkill -f \"$P\"; ls'",
            "ssh app-host 'cd /srv && python3 - <<EOF\nimport json\nprint(json.dumps({\"a\": 1}))\nEOF'",
            "ssh app-host 'python3 - <<EOF\nimport re\nm = re.findall(r\"\\\"val\\\": ([0-9.]+)\", s)\nEOF'",
            "ssh app-host 'cat > /tmp/a.sh <<-END\n\techo hi\n\tEND'",
            "ssh app-host 'python3 - <<-EOF\n\timport os\n\tprint(1)\n\tEOF'",
            "ssh app-host 'python3 - <<EOF\nn = $(nproc)\nEOF'",
            "ssh app-host 'python3 run.py --in - <<EOF\nnot python at all {{\nEOF'",
            "ssh -o ConnectTimeout=8 app-host 'cd /srv && python3 - <<'\"'\"'EOF'\"'\"'\np = 1\nEOF'",
            'ssh app-host "python3 - <<PY\nprint(1)\nPY"',
            "ssh app-host \"python3 - <<'PY'\nprint('\\$HOME')\nPY\"",
            "ssh app-host 'pgrep -fa server.py | head'",
            "pkill -f run.py; echo x",
            "python3 - <<'PY'\ncmd = \"ssh app-host 'python3 - <<EOF'\"\nprint(cmd)\nPY",
            'git commit -m "ssh app-host \'pkill -f x; ls\' test"',
            "echo run ssh app-host 'pkill -f x; ls'",
            "ssh app-host 'pgrep -fa server' | tee log; bash -c 'pkill -f local.py; sleep 1'",
            "ssh app-host \"python3 -c 'print(1 << 3)'\"",
            "ssh app-host 'cat <<< hello'",
            "ssh app-host 'ls /tmp' | python3 - <<'PY'\nimport sys\nprint(sys.stdin.read())\nPY",
            "ssh app-host 'pkill -f run.py; ls' # ssh-check: off intentional restart",
            "ssh app-host 'cd /srv\npkill -f run.py; ls' # ssh-check: off multi-line",
            "ssh app-host 'cat > f <<EOF\nit'\\''s fine\nEOF'",
            "ssh app-host 'python3 - <<EOF\nx = \"'\"$LOCAL\"'\"\nEOF'",
            "ssh app-host 'N=5; python3 - <<EOF\nn = $N\nEOF'",
            "ssh app-host 'true && echo ok'",
            "ssh app-host 'bash -c \"pkill -f [x]yz\"; ls'",
            "ssh app-host '" + ("x" * 200000) + "'",
            "",
        ]
        for cmd in allow_cases:
            with self.subTest(cmd=cmd[:90]):
                res = self._check(cmd)
                self.assertEqual(res.returncode, 0, f"expected allow for {cmd[:90]!r}: {res.stderr}")

    def test_malformed_json_fails_open(self) -> None:
        for bad in ("not json", "", "null", "[1, 2]"):
            res = _run_hook(SSH_GUARD, None, raw_stdin=bad)
            self.assertEqual(res.returncode, 0)


class TestGitDestructiveGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="gitguard-test-")
        self.repo1 = os.path.join(self.tmp, "repo1")
        self.repo2 = os.path.join(self.tmp, "repo2")
        self.other = os.path.join(self.tmp, "other")
        for d in (self.repo1, self.repo2, self.other):
            os.makedirs(os.path.join(d, "sub"))
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(["git", "-C", d, "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", d, "config", "user.name", "Test"], check=True)
            with open(os.path.join(d, "README.md"), "w", encoding="utf-8") as fh:
                fh.write("hello\n")
            subprocess.run(["git", "-C", d, "add", "README.md"], check=True)
            subprocess.run(["git", "-C", d, "commit", "-q", "-m", "init"], check=True)

        # Create a separate worktree of repo1 (must NOT be blocked!)
        self.worktree = os.path.join(self.tmp, "wt1")
        subprocess.run(
            ["git", "-C", self.repo1, "worktree", "add", "-q", "-b", "wt-branch", self.worktree],
            check=True,
        )
        self.protected_env = {
            "GIT_GUARD_PROTECTED_DIRS": f"{self.repo1}{os.pathsep}{self.repo2}",
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _check(
        self,
        cmd: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        effective_env = self.protected_env if env is None else env
        return _run_hook(
            GIT_GUARD,
            {
                "tool_name": "Bash",
                "tool_input": {"command": cmd},
                "cwd": cwd or self.repo1,
            },
            env=effective_env,
        )

    def test_safe_noop_when_env_unset(self) -> None:
        res = self._check("git reset --hard HEAD", cwd=self.repo1, env={})
        self.assertEqual(res.returncode, 0)
        res = self._check("git stash", cwd=self.repo1, env={"GIT_GUARD_PROTECTED_DIRS": "  "})
        self.assertEqual(res.returncode, 0)

    def test_blocks_destructive_ops_in_protected_repos(self) -> None:
        deny_cases = [
            ("git reset --hard HEAD", self.repo1),
            ("git reset --har", self.repo1),
            ("git checkout -- README.md", self.repo1),
            ("git checkout main", self.repo1),
            ("git switch -c new-branch", self.repo1),
            ("git restore README.md", self.repo1),
            ("git restore --staged --worktree README.md", self.repo1),
            ("git stash", self.repo1),
            ("git stash push -m wip", self.repo1),
            ("git clean -fd", self.repo1),
            ("git clean --forc -d", self.repo1),
            ("git pull --rebase --autostash", self.repo1),
            ("git rebase --autostash main", self.repo1),
            ("git merge --autostash other", self.repo1),
            # Second protected repo & subdirs
            ("git stash", self.repo2),
            ("git stash", os.path.join(self.repo1, "sub")),
            # Directory tracking
            (f"cd {self.repo1}/sub && git stash", self.other),
            (f"cd -P {self.repo2} && git stash", self.other),
            (f"pushd {self.repo1} && git reset --hard", self.other),
            (f"git -C {self.repo1} reset --hard", self.other),
            (f"D={self.repo1}; cd $D && git stash", self.other),
            ("cd /nonexistent-dir-xyz; git stash", self.repo1),
            (f"(cd {self.repo1} && git stash)", self.other),
            # Wrappers, compound commands, continuations, heredocs
            ("GIT_PAGER=cat git checkout .", self.repo1),
            ("(git stash)", self.repo1),
            ("{ git stash; }", self.repo1),
            ("if true; then git stash; fi", self.repo1),
            ("for f in a; do git checkout $f; done", self.repo1),
            ("x=$(git stash)", self.repo1),
            ("x=`git stash`", self.repo1),
            ("! git stash", self.repo1),
            ("command git stash", self.repo1),
            ("env GIT_PAGER=cat git stash", self.repo1),
            ("time git stash", self.repo1),
            ("nice -n 5 git stash", self.repo1),
            ("timeout 5 git stash", self.repo1),
            ("sudo git stash", self.repo1),
            ("eval git stash", self.repo1),
            ("bash -c 'git stash'", self.repo1),
            ("bash -lc 'git stash'", self.repo1),
            ("echo f | xargs git checkout", self.repo1),
            (r"find . -name x -exec git checkout {} \;", self.repo1),
            ("2>/dev/null git stash", self.repo1),
            ("git \\\nstash", self.repo1),
            ("git reset \\\n--hard", self.repo1),
            ("bash <<'EOF'\ngit stash\nEOF", self.repo1),
            # Invalid overrides must still deny
            ("git stash # git-guard: off", self.repo1),
            ("echo '# git-guard: off reason' && git stash", self.repo1),
        ]
        for cmd, cwd in deny_cases:
            with self.subTest(cmd=cmd):
                res = self._check(cmd, cwd=cwd)
                self.assertEqual(res.returncode, 2, f"expected deny for {cmd!r}")

    def test_env_var_expansion_in_git_minus_c(self) -> None:
        env = dict(self.protected_env, MYREPO=self.repo1)
        res = self._check('git -C "$MYREPO" stash', cwd=self.other, env=env)
        self.assertEqual(res.returncode, 2)

    def test_allows_safe_ops_and_unprotected_repos(self) -> None:
        allow_cases = [
            ("git reset HEAD~1", self.repo1),
            ("git reset --keep origin/main", self.repo1),
            ("git restore --staged README.md", self.repo1),
            ("git restore -S README.md", self.repo1),
            ("git stash list", self.repo1),
            ("git stash show", self.repo1),
            ("git stash create", self.repo1),
            ("git clean -n", self.repo1),
            ("git clean -nfd", self.repo1),
            ("git checkout --help", self.repo1),
            ("git status --short && git log -1", self.repo1),
            ("git pull --rebase", self.repo1),
            # Unprotected throwaway repo & separate worktree
            ("git reset --hard HEAD", self.other),
            ("git reset --hard HEAD", self.worktree),
            (f"cd {self.other} && git reset --hard", self.repo1),
            (f"git -C {self.other} checkout main", self.repo1),
            (f"pushd {self.other} && git stash", self.repo1),
            (f"cd {self.other} && cd - && cd {self.other} && git stash", self.repo1),
            # Mentions in prose / Python heredocs
            ('git commit -m "never git reset --hard here"', self.repo1),
            ("grep -n 'git stash' README.md", self.repo1),
            ("python3 - <<'EOF'\nprint('git stash')\nEOF", self.repo1),
            # Valid override with reason
            ("git stash # git-guard: off clearing my scratch file", self.repo1),
        ]
        for cmd, cwd in allow_cases:
            with self.subTest(cmd=cmd):
                res = self._check(cmd, cwd=cwd)
                self.assertEqual(res.returncode, 0, f"expected allow for {cmd!r}: {res.stderr}")

    def test_malformed_and_non_bash_fail_open(self) -> None:
        res = _run_hook(
            GIT_GUARD,
            {"tool_name": "Read", "tool_input": {"command": "git stash"}},
            env=self.protected_env,
        )
        self.assertEqual(res.returncode, 0)
        res = _run_hook(GIT_GUARD, None, env=self.protected_env, raw_stdin="not json")
        self.assertEqual(res.returncode, 0)


class TestProtectedFileGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="fileguard-test-")
        self.project = os.path.join(self.tmp, "project")
        self.marker_dir = os.path.join(self.tmp, "markers")
        os.makedirs(os.path.join(self.project, "sub"))
        os.makedirs(os.path.join(self.project, "docs", "examples"))
        os.makedirs(os.path.join(self.project, ".claude", "skills", "demo"))
        os.makedirs(self.marker_dir)

        self.list_path = os.path.join(self.tmp, "protected.txt")
        with open(self.list_path, "w", encoding="utf-8") as fh:
            fh.write(
                "# Policy list\n"
                "CLAUDE.md\n"
                "AGENTS.md\n"
                "*/CLAUDE.md\n"
                "*/AGENTS.md\n"
                ".claude/skills/*/SKILL.md\n"
                "*/memory/MEMORY.md\n"
                "!*/SCRATCHPAD.md\n"
                "!docs/examples/*\n"
            )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _base_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            "PROTECTED_FILES_LIST": self.list_path,
            "PROTECTED_FILES_ROOT": self.project,
            "PROTECTED_FILES_MARKER_DIR": self.marker_dir,
            "AGENT_SESSION_ID": "sess-1",
        }
        if extra:
            env.update(extra)
        return env

    def _invoke(
        self,
        tool: str,
        file_path: str,
        env: dict[str, str] | None = None,
        field: str = "file_path",
    ) -> dict | None:
        res = _run_hook(
            FILE_GUARD,
            {
                "tool_name": tool,
                "tool_input": {field: file_path},
                "cwd": self.project,
            },
            env=self._base_env() if env is None else env,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        if not res.stdout.strip():
            return None
        return json.loads(res.stdout)

    def test_blocks_protected_files_across_edit_tools(self) -> None:
        cases = [
            ("Write", os.path.join(self.project, "CLAUDE.md"), "file_path"),
            ("Edit", os.path.join(self.project, "AGENTS.md"), "file_path"),
            ("MultiEdit", os.path.join(self.project, "sub", "CLAUDE.md"), "file_path"),
            ("Write", os.path.join(self.project, ".claude", "skills", "demo", "SKILL.md"), "file_path"),
            ("Edit", os.path.join(self.tmp, "external", "memory", "MEMORY.md"), "file_path"),
            ("NotebookEdit", os.path.join(self.project, "CLAUDE.md"), "notebook_path"),
            # Relative path & traversal normalization
            ("Edit", "CLAUDE.md", "file_path"),
            ("Edit", "sub/../CLAUDE.md", "file_path"),
        ]
        for tool, path, field in cases:
            with self.subTest(tool=tool, path=path):
                out = self._invoke(tool, path, field=field)
                self.assertIsNotNone(out, f"expected deny for {path}")
                self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_blocks_symlink_to_protected_file(self) -> None:
        target = os.path.join(self.project, "CLAUDE.md")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write("# instructions\n")
        link = os.path.join(self.project, "alias.md")
        os.symlink(target, link)
        out = self._invoke("Edit", link)
        self.assertIsNotNone(out)
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_allows_unlisted_and_negated_paths(self) -> None:
        cases = [
            os.path.join(self.project, "src", "app.py"),
            os.path.join(self.project, "docs", "examples", "CLAUDE.md"),
            os.path.join(self.project, "sub", "SCRATCHPAD.md"),
        ]
        for path in cases:
            with self.subTest(path=path):
                self.assertIsNone(self._invoke("Write", path))

    def test_session_unlock_and_lock_cli(self) -> None:
        target = os.path.join(self.project, "CLAUDE.md")
        self.assertIsNotNone(self._invoke("Edit", target))

        # Unlock session sess-1
        res = subprocess.run(
            [sys.executable, FILE_GUARD, "--unlock"],
            capture_output=True,
            text=True,
            env=_clean_env(self._base_env()),
            check=True,
        )
        self.assertTrue(os.path.exists(res.stdout.strip()))

        # sess-1 is now allowed
        self.assertIsNone(self._invoke("Edit", target))

        # Different session sess-2 remains locked
        out_other = self._invoke("Edit", target, env=self._base_env({"AGENT_SESSION_ID": "sess-2"}))
        self.assertIsNotNone(out_other)
        self.assertEqual(out_other["hookSpecificOutput"]["permissionDecision"], "deny")

        # Re-lock sess-1
        subprocess.run(
            [sys.executable, FILE_GUARD, "--lock"],
            capture_output=True,
            text=True,
            env=_clean_env(self._base_env()),
            check=True,
        )
        self.assertIsNotNone(self._invoke("Edit", target))

    def test_one_command_escape_hatch(self) -> None:
        target = os.path.join(self.project, "CLAUDE.md")
        out = self._invoke("Edit", target, env=self._base_env({"PROTECTED_FILE_EDIT_OK": "1"}))
        self.assertIsNone(out)

    def test_fail_closed_when_list_missing_or_empty(self) -> None:
        missing_env = self._base_env({"PROTECTED_FILES_LIST": os.path.join(self.tmp, "nope.txt")})
        # Instruction-like files MUST fail closed
        for name in ("CLAUDE.md", "AGENTS.md", "SKILL.md", "MEMORY.md"):
            out = self._invoke("Edit", os.path.join(self.project, name), env=missing_env)
            self.assertIsNotNone(out, f"expected fail-closed deny for {name}")
            self.assertIn("failing closed", out["hookSpecificOutput"]["permissionDecisionReason"])

        # Ordinary source files remain editable so broken config never wedges coding
        self.assertIsNone(self._invoke("Edit", os.path.join(self.project, "src", "main.py"), env=missing_env))

        # Empty / comments-only list also fails closed on instruction-like files
        empty_list = os.path.join(self.tmp, "empty.txt")
        with open(empty_list, "w", encoding="utf-8") as fh:
            fh.write("# only comments\n\n")
        empty_env = self._base_env({"PROTECTED_FILES_LIST": empty_list})
        out = self._invoke("Edit", os.path.join(self.project, "CLAUDE.md"), env=empty_env)
        self.assertIsNotNone(out)

        # Unset PROTECTED_FILES_LIST with no .protected-files fails closed on CLAUDE.md
        unset_env = {
            "PROTECTED_FILES_ROOT": self.project,
            "PROTECTED_FILES_MARKER_DIR": self.marker_dir,
        }
        out = self._invoke("Edit", os.path.join(self.project, "CLAUDE.md"), env=unset_env)
        self.assertIsNotNone(out)
        self.assertIsNone(self._invoke("Edit", os.path.join(self.project, "app.py"), env=unset_env))

    def test_default_dotfile_list_and_audit_log(self) -> None:
        dotfile = os.path.join(self.project, ".protected-files")
        with open(dotfile, "w", encoding="utf-8") as fh:
            fh.write("CUSTOM_RULE.md\n")
        log_path = os.path.join(self.tmp, "file_audit.jsonl")
        env = {
            "PROTECTED_FILES_ROOT": self.project,
            "PROTECTED_FILES_MARKER_DIR": self.marker_dir,
            "AGENT_GUARD_LOG": log_path,
        }
        out = self._invoke("Write", os.path.join(self.project, "CUSTOM_RULE.md"), env=env)
        self.assertIsNotNone(out)
        with open(log_path, encoding="utf-8") as fh:
            row = json.loads(fh.readline())
        self.assertEqual(row["guard"], "protected_file_guard")
        self.assertEqual(row["verdict"], "deny")

    def test_non_edit_tools_and_malformed_payload(self) -> None:
        self.assertIsNone(self._invoke("Read", os.path.join(self.project, "CLAUDE.md")))
        res = _run_hook(FILE_GUARD, None, env=self._base_env(), raw_stdin="not json")
        self.assertEqual(res.returncode, 0)
        self.assertEqual(res.stdout, "")


if __name__ == "__main__":
    unittest.main()
