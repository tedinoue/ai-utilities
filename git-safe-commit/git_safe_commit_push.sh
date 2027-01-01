#!/usr/bin/env bash
# git_safe_commit_push.sh — serialize pathspec-scoped commit and push across
# concurrent agents sharing a single git working tree.
#
# Invariants:
#   1. Portable atomic mkdir mutex (with cross-platform stale-lock recovery)
#      serializes concurrent commit+push invocations per repository.
#   2. Pathspec-scoped staging & commit (`git add` + `git commit -- <paths>`)
#      prevents over-capturing unrelated files staged by concurrent sessions.
#   3. `-F <msgfile>` reads commit prose from a file without shell re-parsing,
#      preventing backtick/quote command substitution or quoting breaks.
#   4. Never rebases or autostashes a dirty working tree (protects concurrent
#      sessions' uncommitted tracked edits). When the remote has moved while
#      the shared tree is dirty, replays ONLY this run's commit onto the remote
#      branch in a temporary detached worktree and pushes from there, leaving
#      the shared working tree, index, and HEAD untouched.
#
# Usage:
#   git_safe_commit_push.sh "<commit message>" [<path>...]
#   git_safe_commit_push.sh -F <msgfile> [<path>...]
#
# Environment variables (all optional):
#   GIT_SAFE_WORKSPACE        Repository root (default: git rev-parse --show-toplevel)
#   GIT_SAFE_REMOTE           Remote name (default: origin)
#   GIT_SAFE_BRANCH           Target branch (default: current checked-out branch)
#   GIT_SAFE_LOG              Log file path (default: ${TMPDIR:-/tmp}/git_safe_commit_push.log)
#   GIT_SAFE_LOCK_STALE_SEC   Seconds before an abandoned lock is broken (default: 300)
#   GIT_SAFE_LOCK_WAIT_TRIES  0.5s wait iterations before unlocked fallback (default: 120)
#   GIT_SAFE_PUSH_RETRIES     Rebase+push retry attempts on clean tree (default: 4)
#
# Exit codes:
#   0 — pushed (directly or via temporary worktree), nothing to commit, or
#       push DEFERRED on a dirty tree (commit is durable locally)
#   1 — usage/precondition error, commit failed, rebase conflict, or push
#       failed after retries on a clean tree

set -e

usage() {
  cat <<'EOF'
Usage:
  git_safe_commit_push.sh "<commit message>" [<path>...]
  git_safe_commit_push.sh -F <msgfile> [<path>...]

Options:
  -F <msgfile>  Read commit message verbatim from file (recommended for prose
                containing quotes, backticks, or shell metacharacters).
  -h, --help    Show this help text.
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

# Read -F message file BEFORE changing directories so caller-relative paths resolve.
if [ "${1:-}" = "-F" ]; then
  MSGFILE="${2:?usage: git_safe_commit_push.sh -F <msgfile> [path...]}"
  [ -f "$MSGFILE" ] || { echo "REFUSED: -F '$MSGFILE' does not exist. Nothing committed." >&2; exit 1; }
  MSG="$(cat "$MSGFILE")"
  case "$MSG" in
    *[![:space:]]*) : ;;
    *) echo "REFUSED: -F '$MSGFILE' is empty or whitespace-only. Nothing committed." >&2; exit 1 ;;
  esac
  shift 2
  [ $# -gt 0 ] || echo "NOTE: -F with no paths -> legacy whole-index commit (or a clean no-op if nothing is staged). Pass explicit paths to avoid over-capture." >&2
else
  MSG="${1:?usage: git_safe_commit_push.sh <message>|-F <msgfile> [path...]}"
  shift
fi

RAW_PATHS=("$@")
CALLER_PWD="$PWD"
CALLER_PREFIX=""

if [ -n "${GIT_SAFE_WORKSPACE:-}" ]; then
  WORKSPACE="$GIT_SAFE_WORKSPACE"
else
  WORKSPACE="$(git rev-parse --show-toplevel 2>/dev/null)" || {
    echo "git_safe: REFUSED — not inside a git repository (set GIT_SAFE_WORKSPACE or run within a repo)." >&2
    exit 1
  }
  CALLER_PREFIX="$(git rev-parse --show-prefix 2>/dev/null || true)"
fi

if [ ! -d "$WORKSPACE" ]; then
  echo "git_safe: REFUSED — workspace directory does not exist: $WORKSPACE" >&2
  exit 1
fi

# Normalize caller-relative paths when invoked from a repo subdirectory.
PATHS=()
for p in "${RAW_PATHS[@]}"; do
  if [ -z "${GIT_SAFE_WORKSPACE:-}" ] && [ -n "$CALLER_PREFIX" ]; then
    case "$p" in
      /*|:*) PATHS+=("$p") ;;
      *)
        if [ -e "$CALLER_PWD/$p" ] || [ ! -e "$WORKSPACE/$p" ]; then
          PATHS+=("${CALLER_PREFIX}${p}")
        else
          PATHS+=("$p")
        fi
        ;;
    esac
  else
    PATHS+=("$p")
  fi
done

cd "$WORKSPACE"

GIT_DIR="$(cd "$(git rev-parse --git-dir)" && pwd)"
GIT_COMMON_DIR="$(cd "$(git rev-parse --git-common-dir 2>/dev/null || git rev-parse --git-dir)" && pwd)"
LOCKDIR="$GIT_COMMON_DIR/agent_push.lock"
LOG="${GIT_SAFE_LOG:-${TMPDIR:-/tmp}/git_safe_commit_push.log}"
REMOTE="${GIT_SAFE_REMOTE:-origin}"
CURRENT_BRANCH="$(git symbolic-ref --short -q HEAD 2>/dev/null || true)"
BRANCH="${GIT_SAFE_BRANCH:-$CURRENT_BRANCH}"
LOCK_STALE_SEC="${GIT_SAFE_LOCK_STALE_SEC:-300}"
LOCK_WAIT_TRIES="${GIT_SAFE_LOCK_WAIT_TRIES:-120}"
PUSH_RETRIES="${GIT_SAFE_PUSH_RETRIES:-4}"

if [ -z "$BRANCH" ]; then
  echo "git_safe: REFUSED — HEAD is detached; checkout a branch or set GIT_SAFE_BRANCH." >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%FT%TZ) [pid $$] $*" >> "$LOG"; }

# Cross-platform file modification time (epoch seconds): macOS/BSD (`stat -f %m`)
# and Linux/GNU (`stat -c %Y`), with numeric validation fallback.
_mtime() {
  local m=""
  case "$(uname -s)" in
    Darwin|FreeBSD|OpenBSD|NetBSD)
      m="$(stat -f %m "$1" 2>/dev/null || true)"
      ;;
    *)
      m="$(stat -c %Y "$1" 2>/dev/null || true)"
      ;;
  esac
  case "$m" in
    ''|*[!0-9]*)
      m="$(stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || true)"
      case "$m" in
        ''|*[!0-9]*) echo 0; return ;;
      esac
      ;;
  esac
  echo "$m"
}

# ---- Acquire portable mkdir mutex; break abandoned stale locks ----
acquired=0
tries=0
while [ "$tries" -lt "$LOCK_WAIT_TRIES" ]; do
  if mkdir "$LOCKDIR" 2>/dev/null; then
    acquired=1
    break
  fi
  if [ -d "$LOCKDIR" ]; then
    mtime="$(_mtime "$LOCKDIR")"
    if [ "$mtime" -gt 0 ]; then
      age=$(( $(date +%s) - mtime ))
      if [ "$age" -gt "$LOCK_STALE_SEC" ]; then
        log "breaking stale push-lock (${age}s old > ${LOCK_STALE_SEC}s)"
        rm -rf "$LOCKDIR"
        continue
      fi
    fi
  fi
  tries=$((tries + 1))
  sleep 0.5
done

WT_BASE=""
cleanup() {
  if [ -n "$WT_BASE" ]; then
    git -C "$WORKSPACE" worktree remove --force "$WT_BASE/w" >/dev/null 2>&1 || true
    rm -rf "$WT_BASE"
    git -C "$WORKSPACE" worktree prune >/dev/null 2>&1 || true
  fi
  [ "$acquired" = 1 ] && rm -rf "$LOCKDIR"
  return 0
}
trap cleanup EXIT
trap 'exit 130' INT TERM

if [ "$acquired" != 1 ]; then
  log "could not acquire push-lock after ${LOCK_WAIT_TRIES} tries; proceeding best-effort (unlocked)"
fi

THIS_COMMIT=""
MSG_SUMMARY="$(printf '%s' "$MSG" | head -n 1 | cut -c1-120)"

# ---- Stage & commit (pathspec-scoped when paths are given) ----
if [ "${#PATHS[@]}" -gt 0 ]; then
  GOOD_PATHS=()

  # Retry transient .git/index.lock contention without retrying real errors.
  git_add_retry() {
    local tries=0 err=""
    while true; do
      if err="$(git add -- "$1" 2>&1)"; then
        [ -n "$err" ] && log "$err"
        return 0
      fi
      [ -n "$err" ] && log "$err"
      tries=$((tries + 1))
      if [ "$tries" -lt 8 ] && { [ -e "$GIT_DIR/index.lock" ] || printf '%s' "$err" | grep -q 'index\.lock'; }; then
        log "index.lock held by another session — retry $tries for $1"
        sleep 1
        continue
      fi
      return 1
    done
  }

  for p in "${PATHS[@]}"; do
    if git_add_retry "$p"; then
      GOOD_PATHS+=("$p")
    elif [ ! -e "$p" ] && ! git diff --cached --quiet -- "$p" 2>/dev/null; then
      # Removal already staged in the index while file is gone from disk.
      GOOD_PATHS+=("$p")
      log "staged deletion passed through: $p"
    elif [ ! -e "$p" ] && git diff --cached --quiet -- "$p" 2>/dev/null \
         && ! git ls-files --error-unmatch -- "$p" >/dev/null 2>&1; then
      # Consumed/removed by a concurrent session before we staged it.
      log "SKIP vanished path (consumed concurrently): $p"
    elif git check-ignore -q -- "$p"; then
      # Ignored path must not abort staging of surviving owned paths.
      log "SKIP ignored owned path (git add refused): $p"
    else
      log "SKIP owned path: git add failed unexpectedly (existing, not ignored): $p"
      echo "git_safe: SKIPPED $p — git add failed (see $LOG); it is NOT in this commit." >&2
    fi
  done

  if [ "${#GOOD_PATHS[@]}" -eq 0 ]; then
    log "no owned paths survived staging; nothing to commit"
    echo "git_safe: NOTHING COMMITTED — no listed path had stageable changes." >&2
  elif git diff --cached --quiet -- "${GOOD_PATHS[@]}" 2>/dev/null; then
    log "no changes in owned paths; nothing to commit"
    echo "git_safe: NOTHING COMMITTED — listed paths have no changes." >&2
  else
    if ! git commit -m "$MSG" -- "${GOOD_PATHS[@]}" >> "$LOG" 2>&1; then
      log "commit failed (pathspec)"
      echo "git_safe: COMMIT FAILED (pathspec) — nothing committed; paths may remain staged in the index." >&2
      exit 1
    fi
    log "committed (${#GOOD_PATHS[@]} paths): $MSG_SUMMARY"
    THIS_COMMIT="$(git rev-parse HEAD)"
  fi
elif git diff --cached --quiet 2>/dev/null; then
  log "nothing staged; nothing to commit"
  echo "git_safe: NOTHING COMMITTED — nothing was staged." >&2
else
  log "WARNING: no-pathspec (legacy) commit — commits the entire shared index. Prefer explicit paths to prevent over-capture."
  if ! git commit -m "$MSG" >> "$LOG" 2>&1; then
    log "commit failed"
    exit 1
  fi
  log "committed: $MSG_SUMMARY"
  THIS_COMMIT="$(git rev-parse HEAD)"
fi

# ---- Push (with dirty-tree protection and temporary worktree replay) ----
PUSHED=""

push_via_worktree() {
  if [ -z "$THIS_COMMIT" ]; then
    log "worktree push: this run made no commit; nothing of its own to push"
    return 1
  fi
  if [ "$(git symbolic-ref --short -q HEAD 2>/dev/null || true)" != "$BRANCH" ]; then
    log "worktree push: checked-out branch does not match target '$BRANCH'; not pushing"
    return 1
  fi
  local subj
  subj="$(git log -1 --format=%s "$THIS_COMMIT" | cut -c1-100)"
  git worktree prune >/dev/null 2>&1 || true
  git fetch -q "$REMOTE" "$BRANCH" >> "$LOG" 2>&1 || { log "worktree push: fetch failed"; return 1; }
  WT_BASE="$(mktemp -d "${TMPDIR:-/tmp}/git_safe_wt.XXXXXX")" || { WT_BASE=""; return 1; }
  local wt="$WT_BASE/w" rc=1
  if ! git worktree add -q --detach "$wt" "$REMOTE/$BRANCH" >> "$LOG" 2>&1; then
    log "worktree push: worktree add failed"
  elif ! git -C "$wt" cherry-pick "$THIS_COMMIT" >> "$LOG" 2>&1; then
    git -C "$wt" cherry-pick --abort >/dev/null 2>&1 || true
    log "worktree push: cherry-pick of ${THIS_COMMIT:0:9} ($subj) conflicts with $REMOTE/$BRANCH; not pushing"
  elif ! git -C "$wt" push "$REMOTE" "HEAD:$BRANCH" >> "$LOG" 2>&1; then
    log "worktree push: push rejected"
  else
    PUSHED="$(git -C "$wt" rev-parse --short=9 HEAD)"
    log "worktree push: pushed ${THIS_COMMIT:0:9} ($subj) as $PUSHED"
    rc=0
  fi
  git worktree remove --force "$wt" >> "$LOG" 2>&1 || log "worktree push: could not remove $wt"
  rm -rf "$WT_BASE"
  WT_BASE=""
  git worktree prune >/dev/null 2>&1 || true
  return "$rc"
}

n=0
while [ "$n" -lt "$PUSH_RETRIES" ]; do
  if git status --porcelain 2>/dev/null | grep -q -v '^??'; then
    log "tracked uncommitted changes present; skipping rebase to protect concurrent edits"
    if git push "$REMOTE" "$BRANCH" >> "$LOG" 2>&1; then
      log "push ok (no rebase needed)"
      exit 0
    fi
    for _t in 1 2; do
      if push_via_worktree; then
        echo "git_safe: remote moved while working tree was dirty; commit pushed via a temporary detached worktree without touching the shared working tree, index, or HEAD." >&2
        echo "git_safe: local clone still holds twin commit ${THIS_COMMIT:0:9} of pushed ${PUSHED}; a subsequent clean-window 'git pull --rebase' drops it automatically (matching patch-id), or clear manually once the index is clean (verify 'git diff --cached --quiet', matching patch-ids, and no overlapping dirty files, then 'git reset --keep ${REMOTE}/${BRANCH}')." >&2
        exit 0
      fi
    done
    log "push rejected + dirty tree: DEFERRED — commit is durable locally; next clean-window run will rebase+push"
    echo "git_safe: PUSH DEFERRED — commit is LOCAL ONLY (remote moved and working tree is dirty; worktree replay did not push). Do not report as pushed until a clean-window run rebases." >&2
    exit 0
  fi

  if ! git pull --rebase "$REMOTE" "$BRANCH" >> "$LOG" 2>&1; then
    if [ -d "$GIT_DIR/rebase-merge" ] || [ -d "$GIT_DIR/rebase-apply" ]; then
      git rebase --abort >> "$LOG" 2>&1 || true
      log "pull --rebase hit conflict; aborted rebase to preserve clean checkout"
      echo "git_safe: REBASE CONFLICT — aborted rebase; your commit remains local on $BRANCH." >&2
      exit 1
    fi
    log "pull --rebase warned (continuing)"
  fi

  if git push "$REMOTE" "$BRANCH" >> "$LOG" 2>&1; then
    log "push ok"
    exit 0
  fi
  n=$((n + 1))
  log "push rejected; retry ${n}/${PUSH_RETRIES}"
  sleep 1
done

log "push failed after ${PUSH_RETRIES} retries; commit is local (working tree intact)"
echo "git_safe: PUSH FAILED after ${PUSH_RETRIES} retries — commit remains local." >&2
exit 1
