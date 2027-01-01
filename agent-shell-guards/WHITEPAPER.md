# Deterministic Shell & File Execution Guards for Coding Agents

## 1. Threat Model: Why Coding Agents Break at the Shell Boundary

Coding agents spend most of their operational budget translating structured intent into POSIX shell commands and file edits. Four recurring failure modes resist system-prompt instructions because prompt prose is read once at session start and forgotten at the keystroke:

1. **Silent backtick execution in double-quoted prose:** An agent writes `git commit -m "fix \`parser.py\` bug"`. POSIX shells execute `parser.py` as command substitution inside double quotes, substitute its (usually empty or error) stdout into the commit message, and still return exit code `0`.
2. **Broken remote SSH payloads and self-killing `pkill -f`:**
   - Nesting a heredoc inside a single-quoted `ssh host '...'` command silently breaks whenever an apostrophe in the script closes the outer single quote, or when backslash-escaped quotes inside an f-string arrive verbatim and fail Python parsing on the remote host.
   - Running `pkill -f PATTERN` inside a remote SSH shell places `PATTERN` in the remote shell's own command line (`bash -c pkill -f PATTERN ...`). The process can match and kill its own parent shell, terminating the SSH connection with exit `255` and leaving downstream commands unexecuted.
3. **Destructive git commands in shared working trees:** When multiple agent sessions or humans work concurrently in the same repository checkout, `git reset --hard`, `git checkout`, `git switch`, `git restore`, `git stash`, `git clean -f`, or `git pull --autostash` silently discards or hides uncommitted edits belonging to another session.
4. **Silent drift of resident instruction files:** Files such as `CLAUDE.md`, `AGENTS.md`, `SKILL.md`, and `MEMORY.md` are loaded into context on every session. Unchecked edits accumulate token overhead and alter behavior for every subsequent session.

---

## 2. Why Deterministic Lexing Beats Regexes and LLM Judges

Boundary guards execute on **every tool call** along the agent's critical path. Two common alternatives fail in production:

- **Raw regular expressions over command strings** cannot distinguish executed syntax from inert prose. A regex looking for `git stash` blocks `git commit -m "avoid git stash"` and `grep 'git stash' docs.md`; a regex looking for backticks blocks safe `<<'EOF'` markdown heredocs.
- **Secondary LLM judges** add hundreds of milliseconds of latency, incur token cost on every tool call, exhibit non-deterministic false positives, and cannot be formally reasoned about when they fail.

Instead, `agent-shell-guards` combines **elimination by construction** (`saferun.py`) with **small, linear-time, deterministic shell lexers** (`shell_lex.py`) that model only the exact syntactic boundaries required by each invariant:

- **Single-pass `O(n)` scanning** with zero external dependencies and ~20 ms Python startup.
- **Quoted-span isolation:** Prose inside quotes, comments, and non-shell heredocs (such as `cat > file` or `python3 - <<'EOF'`) is separated from unquoted shell command syntax before predicates run.
- **Exact payload reconstruction:** For `ssh host '...'`, the lexer joins adjacent quote splices (`'...'\\''...'`) and tracks per-word quote-kind sets (`'`, `"`, `bare`) so checks inspect the exact byte stream the remote shell will see.

---

## 3. Fail-Open vs. Fail-Closed Design Matrix

A single error-handling policy cannot serve all five tools. Whether a guard should fail open or fail closed is determined by **the kind of predicate it evaluates**:

| Tool | Predicate Type | Error Policy | Rationale |
|---|---|---|---|
| `saferun.py` | Launcher performing argument substitution (`@file`, `@-`) | **Fail-closed (`exit 2`)** | Launching a binary with missing, binary, or NUL-corrupted arguments is the exact hazard the launcher exists to eliminate. |
| `bash_quoting_guard.py` | Syntactic scan over arbitrary Bash commands | **Fail-open (`exit 0`)** | Blocking legitimate shell pipelines due to unmodeled shell syntax (`$(...)`, expanding `<<EOF`) or malformed hook JSON is worse than missing an edge case. |
| `ssh_payload_guard.py` | Syntactic scan over `ssh` command arguments | **Fail-open (`exit 0`)** | Unmodeled quoting layers (e.g., double-quoted remote scripts with local variable expansion) are skipped rather than falsely blocked. |
| `git_destructive_guard.py` | Syntactic scan + `git rev-parse` target check | **Fail-open (`exit 0`)** | Unconfigured `GIT_GUARD_PROTECTED_DIRS` is a safe no-op; `git rev-parse` errors or malformed stdin never wedge Bash. |
| `protected_file_guard.py` | Membership test against a closed glob list | **Fail-closed (scoped)** | A missing, unreadable, or empty policy list must not silently disable protection. On list errors, it denies edits to known instruction filenames (`CLAUDE.md`, `AGENTS.md`, `SKILL.md`, `MEMORY.md`, etc.) while still allowing ordinary source files so a broken config cannot wedge general coding. |

---

## 4. Component Specifications

### 4.1 `saferun.py` — Post-Parse Argument Funnel

`saferun.py` eliminates shell quoting bugs by removing the shell from the prose path entirely:

1. The caller writes arbitrary prose to a file (or pipes it on stdin) and invokes `saferun.py <cmd> ... @<file>`.
2. The shell parses only safe filename tokens.
3. `saferun.py` expands arguments in order:
   - `@@x` → literal `@x`
   - `@-` → stdin decoded as UTF-8, trailing `\n` stripped (at most once)
   - `@path` → file decoded as UTF-8, trailing `\n` stripped
   - All other tokens → passed verbatim
4. Every resolved argument is checked for embedded NUL bytes (`\x00`), which are valid UTF-8 (e.g., UTF-16LE text) yet cause `os.execvp` to raise `ValueError`. Any NUL byte, unreadable file, invalid UTF-8 sequence, duplicate `@-`, or empty command exits `2` with nothing executed.
5. Validated `argv` is handed directly to `os.execvp(argv[0], argv)` — no subshell is spawned, so metacharacters remain inert bytes. Execution errors exit `127`.

### 4.2 `bash_quoting_guard.py` — Double-Quoted Backtick Guard

1. Fast-path returns `0` if `` ` `` is absent from the command string.
2. **Inert heredoc stripping:** Quoted heredocs (`<<'TAG' ... TAG` and `<<"TAG" ... TAG`, with optional `-` tab-stripping) are replaced with empty bodies before lexing. Because quoted heredoc bodies undergo no shell expansion, stripping them both prevents false positives on prose inside heredocs *and* preserves backtick checking on subsequent commands in the same invocation.
3. **Precondition gate (fail-open):** If an expanding heredoc (`<<TAG`) or `$(` remains in the stripped command, the guard exits `0` rather than lexing constructs its state machine does not model.
4. **3-state POSIX quote lexer** (`unquoted`, `'`, `"`): skips backslash-escaped characters outside single quotes and inside double quotes, and flags any unescaped `` ` `` while in the `"` state (exit `2` with stderr guidance).

### 4.3 `ssh_payload_guard.py` — Remote SSH Payload Guard

Uses `shell_lex.read_shell()` to tokenize the local command into simple-command segments with per-word quote-kind sets, skips leading assignments/keywords/wrappers (`timeout`, `gtimeout`, `nice`, `env`, `sudo`, `stdbuf`, `setsid`), and parses `ssh` option flags (accounting for single-letter options taking an argument: `BbcDEeFIiJLlmOoPpQRSWw`) to isolate each remote command string.

On each extracted `(payload, quote_kinds)`:

1. **Heredoc integrity check:**
   - Parses `payload` with `read_shell()`. If any heredoc inside `payload` lacks its closing terminator line (`complete == False`), refuses (typically caused by an unescaped apostrophe closing the outer single quote).
   - If `quote_kinds == {"'"}` (purely single-quoted remote command), Python is `>= 3.12`, and the heredoc's receiving command reads Python source from stdin (`python3 -`, `python3`, `python3 -u -`, excluding `-c`, `-m`, or a script filename), validates syntax with `compile(body, "<ssh heredoc>", "exec")`. For unquoted remote heredoc tags (`<<EOF`), skips bodies containing `$` or `` ` `` (remote shell expansion) and collapses `\\` to `\`.
2. **Self-matching `pkill -f` check:**
   - Scans each remote segment (recursing into `bash`/`sh`/`zsh -c` up to depth 3; skipping `exec pkill` because the shell image is replaced before `pkill` scans processes).
   - Detects `-f` (including bundled flags like `-9f` or `--full`), skipping option-value arguments (`--signal`, `-u`, etc.).
   - Allows patterns that cannot match their own command text: bracket regexes (`[s]erver.py`), start anchors (`^...`), and remote `$VAR` references inside single-quoted SSH commands (rejected when the outer SSH command is double-quoted, since the local shell expands `$VAR` before SSH runs).
   - Refuses all other `pkill -f` patterns unconditionally without guessing whether the remote shell optimizes away a subshell fork (since trailing redirects or `EXIT` traps retain the shell).

### 4.4 `git_destructive_guard.py` — Protected-Repository Git Guard

Configured exclusively via `GIT_GUARD_PROTECTED_DIRS` (colon-separated paths; safe no-op when unset). Each configured path is canonicalized via `os.path.realpath` and resolved via `git rev-parse --show-toplevel` so the guard compares repository working-tree roots accurately:

- Subdirectories of a protected repo resolve to the protected root and are guarded.
- Separate `git worktree` checkouts and throwaway clones resolve to distinct top-level roots and remain unblocked.

Execution flow:

1. Joins backslash-newline continuations and runs `shell_lex.split_heredocs()`, scanning the main command plus heredoc bodies that feed a shell (`bash`, `sh`, `zsh`, `ssh`) while skipping text files and non-shell interpreter heredocs (`python`, `perl`, `ruby`, `node`).
2. Runs `shell_lex.lex()` to mask quoted spans, splits on shell control operators, restores quoted segments via `shlex.quote`, and parses with `shlex.split(..., comments=True)`.
3. Strips shell keywords, redirections, assignments, and wrappers (`sudo`, `nice`, `env`, `timeout`, `stdbuf`, `ionice`, `xargs`, `find -exec`), tracks working directory transitions across `cd` / `pushd` (including `-`, `-P`/`-L`, and `$VAR` expansion, leaving `cwd` unchanged on nonexistent targets), recurses into `bash`/`sh`/`zsh -c` (including `-lc`) and `eval` (max depth 3), and resolves `git -C <dir>`.
4. Blocks `reset --hard` (and unambiguous prefixes `--ha...`), `checkout`, `switch`, `restore` (unless `--staged`/`-S` only), `stash` (except `list`/`show`/`create`), `clean` with `-f`/`--force` (unless `-n`/`--dry-run`), and `pull`/`rebase`/`merge` with `--autostash`.

### 4.5 `protected_file_guard.py` — Fail-Closed Policy Gate

Guards `Write`, `Edit`, `MultiEdit`, and `NotebookEdit` calls against a `.gitignore`-style list (`PROTECTED_FILES_LIST`, defaulting to `<root>/.protected-files`):

1. **Candidate path normalization:** Evaluates raw path, `os.path.normpath`, absolute path resolved against project root (blocking `sub/../CLAUDE.md` traversal), `os.path.realpath` (blocking symlink aliases), and project-relative paths. Matching both absolute and relative forms allows a single policy file to protect both in-repo files (`CLAUDE.md`, `*/AGENTS.md`) and external files (`*/memory/MEMORY.md`).
2. **Negation precedence:** Any `!pattern` carve-out overrides all positive patterns regardless of line order.
3. **Per-session unlock marker:** Rather than prompting on every keystroke, unlocking creates an empty session-scoped marker file (`protected_files_unlocked_<sanitized_session_id>`), authorizing deliberate edits for that session without weakening other concurrent sessions.
4. **Scoped fail-closed fallback:** If the policy list cannot be read or contains no positive patterns, edits to known instruction filenames (`CLAUDE.md`, `AGENTS.md`, `SKILL.md`, `MEMORY.md`, `INSTRUCTIONS.md`, `.cursorrules`, `copilot-instructions.md`) are denied with an explicit diagnostic reason, while unrelated source files remain editable.

---

## 5. Hook Protocol & Audit Logging

- **Payload resilience (`hook_io.py`):** `read_payload()` catches both JSON parse failures and valid non-object JSON (`null`, `[]`, `42`, `"str"`), always returning a `dict`.
- **Verdict signaling:**
  - Shell guards (`bash_quoting_guard.py`, `ssh_payload_guard.py`, `git_destructive_guard.py`) exit `0` to allow or exit `2` with actionable remediation on `stderr` to block.
  - `protected_file_guard.py` returns structured `PreToolUse` JSON (`hookSpecificOutput.permissionDecision = "deny"`) on `stdout` with exit `0`.
- **Opt-in JSONL audit log:** Setting `AGENT_GUARD_LOG=/path/to/guards.jsonl` records `{"ts", "guard", "verdict", "preview"}` on every deny or override event. Logging is disabled by default and best-effort so I/O errors can never flip a guard's verdict.
- **Scoped overrides:** `ssh_payload_guard.py` (`# ssh-check: off <reason>`) and `git_destructive_guard.py` (`# git-guard: off <reason>`) honor overrides only in unquoted top-level shell comments accompanied by a non-empty reason, preventing accidental matches inside echoed strings or commit messages.
