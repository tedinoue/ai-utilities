#!/usr/bin/env python3
"""saferun — post-shell-parse argument substitution launcher.

    saferun.py <command> [args...]    replaces any `@<file>` argument with the
                                      contents of `<file>` and execs `<command>`
                                      directly via os.execvp (no second shell).

Why this is safe by construction:
The command line the shell parses contains only safe filename tokens (`@msg.txt`).
`saferun` substitutes the file contents AFTER the shell finishes parsing and
launches the target binary directly via `execvp`. Because no shell parses the
substituted bytes, backticks, `$(...)`, quotes, apostrophes, globs, and newlines
inside prose or structured text remain inert bytes in a single argv element.

Examples:
    # Commit with a multi-line message containing backticks and quotes:
    python3 saferun.py git commit -m @/tmp/commit_msg.txt

    # Pass a rich body to a CLI tool or webhook script without escaping:
    python3 saferun.py notify-cli --title "Release" --body @/tmp/notes.md

    # Read a single argument from stdin:
    printf 'hello `world` $(uname)\n' | python3 saferun.py echo @-

Conventions:
    @file   replaced by UTF-8 contents of `file` (trailing newlines stripped)
    @@x     literal "@x" (escape for real arguments starting with "@")
    @-      replaced by stdin (trailing newlines stripped; allowed at most once)

Exit codes (fail-closed launcher; nothing executes on argument errors):
    2       no command given, missing/unreadable @file, binary/undecodable UTF-8,
            embedded NUL byte (0x00) in any argument, or duplicate @-
    127     target command cannot be executed (execvp OSError)
"""
from __future__ import annotations

import os
import sys
from typing import IO, Sequence


def resolve_args(
    args: Sequence[str],
    stdin: IO[str] | None = None,
) -> tuple[list[str] | None, str | None]:
    """Expand `@file`, `@-`, and `@@` arguments and validate against NUL bytes.

    Returns `(argv, None)` on success, or `(None, error_message)` on error.
    """
    if not args:
        return None, __doc__

    in_stream = stdin if stdin is not None else sys.stdin
    out: list[str] = []
    stdin_used = False

    for a in args:
        if a.startswith("@@"):
            out.append(a[1:])
        elif a == "@-":
            if stdin_used:
                return None, "saferun: @- used twice; nothing executed.\n"
            stdin_used = True
            try:
                if hasattr(in_stream, "buffer"):
                    raw_text = in_stream.buffer.read().decode("utf-8")
                else:
                    raw_text = in_stream.read()
                out.append(raw_text.rstrip("\n"))
            except UnicodeDecodeError as e:
                return None, f"saferun: stdin is not decodable text ({e}); nothing executed.\n"
        elif a.startswith("@") and len(a) > 1:
            path = a[1:]
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    out.append(fh.read().rstrip("\n"))
            except OSError as e:
                return None, f"saferun: cannot read {path!r} ({e.strerror}); nothing executed.\n"
            except UnicodeDecodeError as e:
                return None, f"saferun: {path!r} is not decodable text ({e}); nothing executed.\n"
        else:
            out.append(a)

    for i, arg in enumerate(out):
        if "\x00" in arg:
            return (
                None,
                f"saferun: argument {i} contains a NUL byte; cannot pass to exec; "
                "nothing executed.\n",
            )

    if not out[0]:
        return None, "saferun: resolved command name is empty; nothing executed.\n"

    return out, None


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    out, err = resolve_args(raw)
    if err is not None or out is None:
        sys.stderr.write(err or __doc__)
        return 2
    try:
        os.execvp(out[0], out)
    except OSError as e:
        sys.stderr.write(f"saferun: cannot exec {out[0]!r} ({e.strerror}).\n")
        return 127


if __name__ == "__main__":
    sys.exit(main())
