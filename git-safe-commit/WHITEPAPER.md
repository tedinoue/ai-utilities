# Serialized Pathspec-Scoped Git Commit & Push for Multi-Agent Checkouts

## 1. Problem & Concurrency Model

In multi-agent development environments — where interactive coding sessions, scheduled automation, and background workers operate inside a single shared git working tree — standard git workflows assume a single human writer. Violating that assumption exposes five distinct concurrency hazards:

1. **Over-capture in the shared index:** Session A stages `file_a.py`, then Session B runs `git commit -m "..."` without pathspecs and inadvertently sweeps `file_a.py` into Session B's commit.
2. **Working-tree clobbering via `--autostash`:** When the remote branch advances, running `git pull --rebase --autostash` shelves *all* tracked uncommitted edits across the entire checkout — including live edits belonging to another active session — and reapplies them on top of the rebased tree, risking silent overwrites or stash-pop conflicts.
3. **Transient `.git/index.lock` and push contention:** Concurrent `git add` calls collide on `.git/index.lock`, while simultaneous `git push` calls race into non-fast-forward rejections.
4. **Partial pathspec disappearance:** Between the moment a caller enumerates files to commit and the moment `git add` runs, another session may consume or remove one of those files, or a caller may pass a `.gitignore`-matched path. Passing all paths in a single `git add -- <all>` aborts the entire batch and drops the surviving valid files.
5. **Shell re-parsing of commit prose:** Passing rich markdown commit messages inline on a shell command line exposes unescaped backticks, quotes, and `$(...)` sequences to shell evaluation.

`git_safe_commit_push.sh` resolves all five hazards using only POSIX/Bash primitives and standard `git`.

---

## 2. Core Invariants

1. **Single-writer serialization per repository:** Every commit-and-push sequence acquires a per-repository mutex at `<git-common-dir>/agent_push.lock` using atomic `mkdir`. Locks live inside the git metadata directory, so they are never tracked by git and are shared across linked worktrees of the same clone.
2. **Pathspec isolation:** When explicit paths are provided, staging and committing operate strictly on those paths (`git add -- <p>` followed by `git commit -m <msg> -- <good_paths>`). Unrelated staged entries in the index and unrelated uncommitted working-tree edits remain untouched.
3. **Never mutate a dirty shared working tree during sync:** If `git status --porcelain` reports any tracked uncommitted change (any line not prefixed with `??`), the script **never** runs `git pull --rebase` and **never** uses `--autostash`.
4. **Isolated replay when remote advances on a dirty tree:** When a direct fast-forward push is rejected on a dirty tree, the script replays **only** the commit created by the current invocation onto `<remote>/<branch>` inside a freshly allocated detached `git worktree`, pushes from there, and deletes the temporary worktree on exit (including `INT`/`TERM` via `trap`). The shared working tree, shared index, and local `HEAD` are never modified.
5. **Zero shell evaluation of `-F` prose:** Commit messages read via `-F <msgfile>` are read verbatim from disk before `cd` and passed through double-quoted variable expansion (`-m "$MSG"`), which performs no secondary command substitution or word splitting.

---

## 3. Algorithms & State Transitions

### 3.1 Portable Mutex & Stale-Lock Recovery

```
acquire:
  for tries in 0 .. LOCK_WAIT_TRIES-1:
    if mkdir "$LOCKDIR" succeeds:
      acquired = 1; break
    if "$LOCKDIR" exists:
      age = now_epoch - mtime("$LOCKDIR")
      if mtime > 0 and age > LOCK_STALE_SEC:
        rm -rf "$LOCKDIR"
        continue
    sleep 0.5
```

- **Atomicity:** `mkdir(2)` is atomic on local POSIX filesystems (APFS, ext4, XFS, tmpfs), avoiding the check-then-create races of lockfiles without requiring non-standard tools like `flock(1)` (absent on stock macOS).
- **Cross-platform `mtime`:** `_mtime()` dispatches `stat -f %m` on BSD/macOS and `stat -c %Y` on Linux/GNU, then validates that the result is strictly numeric before comparing against `LOCK_STALE_SEC` (default 300 s), falling back to the alternate flag if a system carries GNU coreutils on macOS or BSD `stat` on Linux.
- **Guaranteed release:** `trap cleanup EXIT` removes `$LOCKDIR` only when `acquired == 1` (preventing an unlocked fallback caller from removing another process's live lock) and tears down any active temporary worktree.

### 3.2 Path-by-Path Staging with Lock Retry

For each caller-supplied path `p`:

1. **Retry `.git/index.lock` contention (`git_add_retry`):** Runs `git add -- "$p"`. On failure, retries up to 8 times (1 s interval) *only* when `.git/index.lock` exists or git's stderr mentions `index.lock`. Non-lock errors return immediately.
2. **Staged deletion passthrough:** If `p` no longer exists on disk (`! -e "$p"`) *and* has a staged diff (`! git diff --cached --quiet -- "$p"`), `p` represents an already-staged removal; append it to `GOOD_PATHS` so the pathspec commit records the deletion.
3. **Concurrently vanished path:** If `p` does not exist on disk, has no staged diff, and is not tracked (`! git ls-files --error-unmatch`), log and skip it without aborting surviving paths.
4. **Ignored path:** If `git check-ignore -q -- "$p"` succeeds, log and skip without aborting surviving paths.
5. **Unexpected failure:** Log and warn on stderr, skip `p`, and continue committing the remaining `GOOD_PATHS`.

Only if `GOOD_PATHS` is non-empty and `git diff --cached --quiet -- "${GOOD_PATHS[@]}"` reports actual staged changes does the script execute `git commit -m "$MSG" -- "${GOOD_PATHS[@]}"` and record `THIS_COMMIT=$(git rev-parse HEAD)`.

### 3.3 Push State Machine

```
loop up to PUSH_RETRIES:
  if tracked uncommitted changes exist (porcelain lines not matching '^??'):
    try `git push <remote> <branch>`
    if ok -> exit 0
    for attempt in 1..2:
      if push_via_worktree(THIS_COMMIT) succeeds:
        emit twin-commit notice to stderr
        exit 0
    emit "PUSH DEFERRED" notice to stderr
    exit 0

  # Clean working tree (only untracked '??' files permitted)
  run `git pull --rebase <remote> <branch>`
  if rebase stopped on conflict (rebase-merge or rebase-apply dir exists):
    run `git rebase --abort`
    exit 1
  if `git push <remote> <branch>` succeeds:
    exit 0
  sleep 1

exit 1  # commit remains local and durable
```

### 3.4 Detached Temporary-Worktree Replay (`push_via_worktree`)

Preconditions checked before creating the worktree:
- `THIS_COMMIT` is non-empty (this run actually created a commit; previously deferred commits belonging to other sessions are never silently pushed out of order).
- `git symbolic-ref --short -q HEAD` matches `$BRANCH` (prevents replaying commits from a feature branch or detached `HEAD` onto a different branch).

Execution steps:
1. `git fetch -q "$REMOTE" "$BRANCH"`.
2. Allocate `WT_BASE=$(mktemp -d "${TMPDIR:-/tmp}/git_safe_wt.XXXXXX")` and attach a detached worktree at `$WT_BASE/w` pointing to `$REMOTE/$BRANCH`.
3. Run `git -C "$wt" cherry-pick "$THIS_COMMIT"`. On conflict, run `cherry-pick --abort` and return failure (falling back to `PUSH DEFERRED`).
4. Run `git -C "$wt" push "$REMOTE" "HEAD:$BRANCH"`.
5. Remove the worktree (`git worktree remove --force`), remove `$WT_BASE`, and run `git worktree prune`.

---

## 4. The Local Twin-Commit Invariant

When `push_via_worktree` succeeds, the remote branch holds the replayed commit `P` while the local branch still holds the original commit `L` (`THIS_COMMIT`) with identical diff (`git patch-id`). The script **deliberately does not** rewrite local `HEAD` or run `git reset --keep <remote>/<branch>`:

- `git reset --keep` resets the entire shared index, which would silently unstage files currently staged by a concurrent session.
- A concurrent commit landing between the push and a reset would be orphaned.
- Preserving the invariant *"the dirty-tree path never touches the shared working tree, index, or HEAD"* guarantees zero data loss.

Resolution of the local twin is automatic on the next clean-window `git pull --rebase` (git detects identical `patch-id`s and drops `L`). Operators needing an immediate fast-forward sync before then can verify `git diff --cached --quiet`, confirm matching patch-ids and non-overlapping dirty files, and run `git reset --keep <remote>/<branch>`.

---

## 5. Failure Boundaries & Non-Goals

| Scenario | Behavior |
|---|---|
| Clean tree + conflicting remote change | `git pull --rebase` fails; script runs `git rebase --abort` so the shared checkout is never left mid-rebase; exits `1`; local commit preserved. |
| Dirty tree + conflicting remote change | Temporary-worktree `cherry-pick` aborts cleanly; worktree removed; exits `0` with `PUSH DEFERRED` on stderr; local commit durable; dirty tree untouched. |
| Detached `HEAD` without `GIT_SAFE_BRANCH` | Refused before acquiring lock or mutating repository (exits `1`). |
| Missing or whitespace-only `-F` file | Refused before acquiring lock or mutating repository (exits `1`). |
| Lock held longer than `LOCK_WAIT_TRIES * 0.5s` | Logs warning and proceeds unlocked best-effort (never removes the active holder's lock on exit). |
| Non-goal: cross-machine locking | `mkdir` locks serialize processes on the same local clone; remote races across separate clones are resolved by the `pull --rebase` retry loop and detached worktree replay. |
