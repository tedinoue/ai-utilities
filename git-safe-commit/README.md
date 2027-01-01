# `git-safe-commit`

Zero-dependency Bash + standard `git` wrapper for serializing pathspec-scoped commits and pushes across concurrent AI agents sharing a single working tree.

See [WHITEPAPER.md](WHITEPAPER.md) for the concurrency model, race taxonomy, temporary-worktree replay protocol, and failure boundaries.

## What it solves

When multiple automated agents or background jobs commit and push from the same local checkout, standard `git add && git commit && git push` sequences fail in predictable ways:

- **Over-capture:** committing the whole index sweeps in another session's staged files.
- **Autostash clobbering:** `git pull --rebase --autostash` shelves and reapplies another live session's uncommitted working-tree edits, risking silent overwrites or stash conflicts.
- **Index and push races:** simultaneous writers collide on `.git/index.lock` or reject each other with non-fast-forward errors.
- **Shell-parsed prose:** commit messages containing backticks, quotes, or `$(...)` break quoting or trigger command substitution when passed inline through a shell.

`git_safe_commit_push.sh` enforces a portable atomic `mkdir` mutex, pathspec-scoped staging, `-F <msgfile>` prose ingestion, dirty-tree rebase protection, and a detached temporary-worktree push fallback when the remote moves while the shared tree is dirty.

## Requirements

- POSIX/Bash shell (compatible with macOS Bash 3.2 and Linux Bash 4+/5+)
- Standard `git` (2.5+ for `git worktree`)
- Standard `stat` (macOS/BSD `stat -f %m` and Linux/GNU `stat -c %Y` both supported)

## Run tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
```

## Usage

### 1. Pathspec-scoped commit and push (recommended)

Pass explicit paths so only your files are staged and committed — including newly created untracked files — without disturbing unrelated staged or unstaged edits in the shared checkout:

```bash
./git_safe_commit_push.sh "Update parser edge-case handling" src/parser.py tests/test_parser.py
```

### 2. Multi-line or prose commit messages (`-F`)

Write the commit message to a file and pass `-F <msgfile>` so quotes, backticks, and `$(...)` are never evaluated by the shell:

```bash
./git_safe_commit_push.sh -F /tmp/commit_msg.txt docs/spec.md src/worker.py
```

### 3. Legacy whole-index commit (no pathspecs)

Calling without path arguments commits whatever is currently staged in the index (logs an over-capture warning):

```bash
./git_safe_commit_push.sh "Commit pre-staged changes"
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GIT_SAFE_WORKSPACE` | `git rev-parse --show-toplevel` | Explicit repository root path (auto-detected from `cwd` when unset) |
| `GIT_SAFE_REMOTE` | `origin` | Remote name to fetch, rebase against, and push to |
| `GIT_SAFE_BRANCH` | Current checked-out branch | Target branch name (script refuses detached `HEAD` unless explicitly set) |
| `GIT_SAFE_LOG` | `${TMPDIR:-/tmp}/git_safe_commit_push.log` | Append-only operational log file |
| `GIT_SAFE_LOCK_STALE_SEC` | `300` | Seconds before an abandoned `.git/agent_push.lock` directory is treated as stale and reclaimed |
| `GIT_SAFE_LOCK_WAIT_TRIES` | `120` | Number of `0.5s` wait iterations (~60 s) before unlocked best-effort fallback |
| `GIT_SAFE_PUSH_RETRIES` | `4` | Rebase-and-push retry attempts on a clean working tree |

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Pushed (directly or via temporary detached worktree), nothing stageable to commit, or push **DEFERRED** on a dirty working tree (commit is durable locally; stderr reports `PUSH DEFERRED`) |
| `1` | Usage/precondition failure, missing/empty `-F` file, commit failure, clean-tree rebase conflict (aborted cleanly), or push rejected after all retries on a clean tree |

## License

MIT — see [LICENSE](../LICENSE).
