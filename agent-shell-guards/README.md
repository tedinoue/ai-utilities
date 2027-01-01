# `agent-shell-guards`

Pure Python standard-library shell safety launcher and deterministic `PreToolUse` guards for coding agents (Claude Code, custom MCP/tool harnesses, and autonomous CLI runners). Zero third-party runtime dependencies.

See [WHITEPAPER.md](WHITEPAPER.md) for the threat model, lexer design, fail-open vs. fail-closed matrix, and language-agnostic reimplementation specification.

## Components

| File | Role | Failure mode | What it prevents |
|---|---|---|---|
| `saferun.py` | CLI launcher | Fail-closed (`exit 2`) | Shell parsing of prose/markdown arguments via post-parse `@file` / `@-` substitution and `os.execvp` (with NUL-byte and binary UTF-8 guards) |
| `bash_quoting_guard.py` | `PreToolUse` (`Bash`) | Fail-open | Unescaped backticks inside double-quoted strings (`"fix \`file.py\`"`) executing silently as command substitution while ignoring inert quoted heredocs (`<<'EOF'`) |
| `ssh_payload_guard.py` | `PreToolUse` (`Bash`) | Fail-open | Remote `pkill -f` self-kills (exit 255) and truncated or syntax-broken Python heredocs nested inside `ssh host '...'` |
| `git_destructive_guard.py` | `PreToolUse` (`Bash`) | Fail-open | Destructive git commands (`reset --hard`, `checkout`/`switch`, `restore`, `stash`, `clean -f`, `--autostash`) targeting repositories listed in `GIT_GUARD_PROTECTED_DIRS` |
| `protected_file_guard.py` | `PreToolUse` (`Write`, `Edit`, `MultiEdit`, `NotebookEdit`) | Fail-closed | Silent edits to resident agent instruction files (`CLAUDE.md`, `AGENTS.md`, `SKILL.md`, `MEMORY.md`) until an explicit per-session unlock marker is present |

Shared internal helpers: `shell_lex.py` (POSIX quote/heredoc lexers) and `hook_io.py` (hardened stdin payload reader + opt-in JSONL audit logger).

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Quick Start

### 1. Pass arbitrary prose safely with `saferun.py`

Write the message or payload to a file, then pass `@<file>` so the shell never parses its contents:

```bash
# Multi-line git commit message containing backticks, quotes, and $(...)
python3 saferun.py git commit -m @/tmp/commit_msg.txt

# Literal argument starting with "@" (escape with "@@")
python3 saferun.py notify-cli --recipient @@ops-team --body @/tmp/notes.md

# Single argument from stdin
printf 'literal `backticks` and $(uname)\n' | python3 saferun.py echo @-
```

### 2. Wire the `PreToolUse` guards in `settings.json`

Example Claude Code / agent harness hook configuration (replace `/path/to/agent-shell-guards` with your checkout path):

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "python3 /path/to/agent-shell-guards/bash_quoting_guard.py"
          },
          {
            "type": "command",
            "command": "python3 /path/to/agent-shell-guards/ssh_payload_guard.py"
          },
          {
            "type": "command",
            "command": "GIT_GUARD_PROTECTED_DIRS=/path/to/shared-repo python3 /path/to/agent-shell-guards/git_destructive_guard.py"
          }
        ]
      },
      {
        "matcher": "Write|Edit|MultiEdit|NotebookEdit",
        "hooks": [
          {
            "type": "command",
            "command": "PROTECTED_FILES_LIST=/path/to/project/.protected-files python3 /path/to/agent-shell-guards/protected_file_guard.py"
          }
        ]
      }
    ]
  }
}
```

### 3. Configure `protected_file_guard.py`

Copy [`protected-files.example.txt`](protected-files.example.txt) to `.protected-files` in your repository (or point `PROTECTED_FILES_LIST` at it):

```gitignore
# Resident instruction files
CLAUDE.md
AGENTS.md
*/CLAUDE.md
*/AGENTS.md
.claude/skills/*/SKILL.md
*/memory/MEMORY.md

# Negation carve-outs override all positive patterns
!*/SCRATCHPAD.md
!docs/examples/*
```

Unlock protected files intentionally for the current session:

```bash
python3 protected_file_guard.py --unlock   # creates per-session unlock marker
python3 protected_file_guard.py --lock     # re-locks session
python3 protected_file_guard.py --check CLAUDE.md
```

Or bypass for a single command with `PROTECTED_FILE_EDIT_OK=1`.

### 4. Intentional per-command overrides

For rare legitimate cases, the SSH and git guards accept an explicit top-level comment with a non-empty reason (comments inside quotes are ignored):

```bash
ssh host 'pkill -f worker.py; ls' # ssh-check: off intentional full-session reset
git stash # git-guard: off shelving my isolated scratch file
```

## Environment Variables

| Variable | Applies to | Default | Purpose |
|---|---|---|---|
| `GIT_GUARD_PROTECTED_DIRS` | `git_destructive_guard.py` | *(unset — safe no-op)* | Colon-separated paths of protected git repositories; throwaway clones and separate git worktrees remain allowed |
| `PROTECTED_FILES_LIST` | `protected_file_guard.py` | `<root>/.protected-files` | `.gitignore`-style list of protected globs and `!` negation carve-outs |
| `PROTECTED_FILES_ROOT` | `protected_file_guard.py` | payload `cwd` or `os.getcwd()` | Root directory used to compute relative paths for pattern matching |
| `PROTECTED_FILES_UNLOCK_MARKER` | `protected_file_guard.py` | `<tempdir>/protected_files_unlocked_<sid>` | Explicit path for the per-session unlock marker file |
| `PROTECTED_FILES_MARKER_DIR` | `protected_file_guard.py` | system temp dir | Directory for per-session unlock markers |
| `AGENT_SESSION_ID` / `CLAUDE_CODE_SESSION_ID` | `protected_file_guard.py` | `default` | Session key scoping the unlock marker |
| `PROTECTED_FILE_EDIT_OK` | `protected_file_guard.py` | *(unset)* | Set to `1` for an explicit one-command bypass |
| `AGENT_GUARD_LOG` | all 4 hooks | *(unset — disabled)* | Optional path to append JSONL audit records (`ts`, `guard`, `verdict`, `preview`) |
