#!/usr/bin/env python3
r"""Bash quoting guard — PreToolUse hook on the Bash tool.

Detects unescaped backticks inside double-quoted spans (e.g.
`git commit -m "fix `foo.py` parsing"`), where POSIX shells silently execute
the backtick span as command substitution and splice its stdout (often empty)
into the string while reporting command success.

Design invariants:
- Inert quoted heredoc bodies (`<<'EOF' ... EOF` and `<<"EOF" ... EOF`) are
  stripped before lexing so safe prose-writing heredocs neither trigger false
  positives nor mask later commands on the same command line.
- Unmodeled constructs — expanding heredocs (`<<EOF`) and `$(...)` command
  substitutions — cause the guard to fail open rather than risk false positives.
- Escaped backticks (`\``) inside double quotes and all single-quoted strings
  pass cleanly.
- Fails open on any internal or payload-shape error.
- Optional JSONL audit logging when `AGENT_GUARD_LOG` is set (disabled by default).
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hook_io import log_event, read_payload  # noqa: E402

_QUOTED_HEREDOC = re.compile(
    r"<<-?\s*(['\"])(\w+)\1.*?\n.*?^\t*\2\s*$", re.S | re.M
)


def backticks_in_double_quotes(cmd: str) -> list[tuple[int, str]]:
    """Lex `'`, `"`, and `\\` as POSIX sh does; return `(index, preview)` hits
    for unescaped backticks inside double-quoted spans.

    Caller guarantees `cmd` contains no expanding heredoc and no `$(`.
    """
    hits: list[tuple[int, str]] = []
    state: str | None = None  # None (unquoted) | "'" | '"'
    i = 0
    n = len(cmd)
    while i < n:
        c = cmd[i]
        if state is None:
            if c == "\\":
                i += 2
                continue
            if c == "'":
                state = "'"
            elif c == '"':
                state = '"'
        elif state == "'":
            if c == "'":
                state = None
        else:  # inside double quotes
            if c == "\\":
                i += 2
                continue
            if c == '"':
                state = None
            elif c == "`":
                lo = max(0, i - 20)
                hi = min(n, i + 20)
                hits.append((i, cmd[lo:hi]))
        i += 1
    return hits


def strip_quoted_heredocs(cmd: str) -> str:
    """Replace quoted heredoc bodies (`<<'TAG'` / `<<"TAG"`) with empty bodies.

    Quoted heredoc bodies are inert to the shell, so removing them prevents
    stray quotes or backticks inside prose from confusing the lexer while
    preserving backtick checks on commands following the heredoc.
    """
    return _QUOTED_HEREDOC.sub(lambda m: "<<'" + m.group(2) + "'\n" + m.group(2), cmd)


def check_command(cmd: str) -> tuple[int, str] | None:
    """Return `(index, preview)` of the first unsafe double-quoted backtick, or None."""
    if not isinstance(cmd, str) or "`" not in cmd:
        return None
    cmd_scan = strip_quoted_heredocs(cmd)
    if re.search(r"<<-?\s*\w", cmd_scan) or "$(" in cmd_scan:
        return None  # unmodeled constructs: fail open
    hits = backticks_in_double_quotes(cmd_scan)
    return hits[0] if hits else None


def main() -> int:
    try:
        data = read_payload()
        if data.get("tool_name") not in (None, "Bash"):
            return 0
        ti = data.get("tool_input")
        cmd = ti.get("command", "") if isinstance(ti, dict) else ""
        hit = check_command(cmd)
    except Exception:  # noqa: BLE001
        return 0  # fail open

    if hit is None:
        return 0

    idx, preview = hit
    log_event("bash_quoting_guard", "deny", preview)
    sys.stderr.write(
        "bash_quoting_guard: unescaped backtick inside double quotes at index "
        f"{idx} (...{preview}...) — inside double quotes, backticks execute as "
        "command substitution while the command may still exit 0.\n"
        "Safe alternatives:\n"
        "  - Write prose to a file and invoke via `saferun.py <cmd> @<file>`\n"
        "  - Single-quote plain text: '...'\n"
        "  - Escape literal backticks (`\\``) or use `$(...)` for intentional substitution.\n"
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
