#!/usr/bin/env python3
"""SSH payload guard — PreToolUse hook on the Bash tool.

Refuses two deterministic classes of `ssh HOST '...'` failures before execution:

1. Self-matching `pkill -f PATTERN` inside a remote shell:
   The remote shell's own command line contains PATTERN, so `pkill -f` can match
   and terminate the SSH session itself (exit 255). Safe forms pass: bracket
   regex (`pkill -f "[s]erver.py"`), anchored pattern (`^...`), remote `$VAR`
   inside single-quoted SSH commands, `exec pkill`, or non-`-f` `pkill`.

2. Broken heredoc inside a quoted remote command:
   Reconstructs the exact payload the remote shell will receive (including
   adjacent quote splices) and refuses when:
   - a heredoc terminator line never arrives (e.g., an unescaped apostrophe
     prematurely closed the outer single quote), or
   - a purely single-quoted remote command feeds a heredoc into Python stdin
     (`python3 -` or `python3`) and `compile()` rejects the received body as a
     `SyntaxError` (Python >= 3.12; skipped when an unquoted tag contains `$` or
     backticks that the remote shell expands first).

Override: add a top-level comment `# ssh-check: off <reason>` outside quotes and
heredoc bodies. Fails open on internal errors. Optional JSONL audit log via
`AGENT_GUARD_LOG` (disabled by default).
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hook_io import log_event, read_payload  # noqa: E402
from shell_lex import SSH_OPTS_WITH_ARG, command_words, read_shell  # noqa: E402

OVERRIDE = re.compile(r"#\s*ssh-check:\s*off\s+\S")
PYTHON_CMD = re.compile(r"(?:^|/)python3?(?:\.\d+)?$")


def ssh_payloads(cmd: str) -> list[tuple[str, set[str]]]:
    """Return `(remote_command, quote_kinds)` for each `ssh [opts] HOST CMD...`."""
    segs, _h, _c = read_shell(cmd)
    out: list[tuple[str, set[str]]] = []
    for seg in segs:
        words = command_words(seg)
        if not words or os.path.basename(words[0]) != "ssh":
            continue
        k = 1
        rest: int | None = None
        while k < len(words):
            w = words[k]
            if w == "--":
                k += 1
                continue
            if w.startswith("-") and len(w) > 1:
                k += 2 if (len(w) == 2 and w[1] in SSH_OPTS_WITH_ARG) else 1
                continue
            rest = k + 1
            break
        if rest is None or rest >= len(words):
            continue
        kinds: set[str] = set()
        args: list[str] = []
        drop_next = False
        for w, kd in seg[len(seg) - (len(words) - rest) :]:
            if drop_next:
                drop_next = False
                continue
            if kd <= {"bare"} and (w.startswith("<<") or re.match(r"^\d*(?:[<>]|&>)", w)):
                drop_next = bool(re.fullmatch(r"\d*(?:>>?|<|&>>?|>&|<&)", w))
                continue
            kinds |= kd
            args.append(w)
        if args and args[0] == "--":
            args = args[1:]
        if args:
            out.append((" ".join(args), kinds))
    return out


def _python_reads_stdin(words: list[str]) -> bool:
    """True when Python reads its script from stdin (`python3 -`, `python3`, `python3 -u -`)."""
    cleaned = [w for w in words if not re.match(r"^\d*[<>]", w) and not w.startswith("<<")]
    if not cleaned or not PYTHON_CMD.search(cleaned[0]):
        return False
    rest: list[str] = []
    k = 1
    while k < len(cleaned):
        w = cleaned[k]
        if w in ("-c", "-m"):
            return False
        if w in ("-W", "-X"):
            k += 2
            continue
        if w.startswith("-") and w != "-":
            k += 1
            continue
        rest.append(w)
        k += 1
    return not rest or rest[0] == "-"


def broken_heredoc(payload: str, kinds: set[str]) -> str | None:
    """Return a refusal reason if a heredoc inside `payload` will not arrive intact."""
    segs, heres, _c = read_shell(payload)
    for si, _tag, tag_quoted, _dash, body, complete in heres:
        if not complete:
            return (
                "the heredoc's end line never arrives "
                "(a quote or apostrophe in the script closed the outer quote)"
            )
        if kinds != {"'"} or sys.version_info < (3, 12):
            continue
        if not _python_reads_stdin(command_words(segs[si]) if si < len(segs) else []):
            continue
        if not tag_quoted:
            if re.search(r"[$`]", body):
                continue
            body = body.replace("\\\\", "\\")
        try:
            compile(body, "<ssh heredoc>", "exec")
        except SyntaxError as e:
            return f"python cannot parse the script as it arrives (line {e.lineno}: {e.msg})"
        except Exception:  # noqa: BLE001
            continue
    return None


def self_matching_kill(
    payload: str,
    kinds: set[str] | frozenset[str] = frozenset("'"),
    depth: int = 0,
) -> str | None:
    """Return a refusal description if `payload` runs a self-matching `pkill -f`."""
    segs, _h, _c = read_shell(payload)
    for seg in segs:
        raw = [w for w, _ in seg]
        if raw and raw[0] == "exec":
            continue
        words = command_words(seg)
        if (
            depth < 3
            and words
            and re.fullmatch(r"(?:ba|da|z)?sh", os.path.basename(words[0]))
            and "-c" in words[1:-1]
        ):
            hit = self_matching_kill(words[words.index("-c") + 1], kinds, depth + 1)
            if hit:
                return hit
        if not words or os.path.basename(words[0]) != "pkill":
            continue
        full = False
        pat: str | None = None
        skip = False
        for w in words[1:]:
            if re.match(r"^\d*[<>]", w):
                continue
            if skip:
                skip = False
                continue
            if w == "--full":
                full = True
                continue
            if w in (
                "--signal", "--uid", "--euid", "--group",
                "--parent", "--session", "--terminal", "--pidfile",
            ):
                skip = True
                continue
            if w.startswith("--"):
                continue
            if w.startswith("-") and len(w) > 1:
                full = full or ("f" in w[1:])
                skip = len(w) == 2 and w[1] in "uUgGPstFL"
                continue
            pat = w
            break
        if not full or pat is None:
            continue
        if "$" in pat and '"' not in kinds:
            continue
        if re.search(r"\[[^\]]+\]", pat) or pat.startswith("^"):
            continue
        return f"pkill -f {pat!r}"
    return None


def verdict(cmd: str) -> str | None:
    """Return `'heredoc:<reason>'` or `'kill:<reason>'` if `cmd` should be denied."""
    for payload, kinds in ssh_payloads(cmd):
        h = broken_heredoc(payload, kinds)
        if h:
            return "heredoc:" + h
        k = self_matching_kill(payload, kinds)
        if k:
            return "kill:" + k
    return None


MSG = {
    "heredoc": (
        "ssh_payload_guard: this heredoc is inside the quoted ssh command and will not "
        "arrive intact: {what}.\n"
        "Feed the script on ssh's stdin outside the quotes with a quoted delimiter so it "
        "passes byte for byte:\n"
        "  ssh host 'cd /path/to/app && python3 -' <<'PY'\n"
        "  ...script...\n"
        "  PY\n"
    ),
    "kill": (
        "ssh_payload_guard: {what} runs inside the remote shell whose own command line "
        "contains the pattern, so it can match itself and terminate the ssh session "
        "(exit 255).\n"
        "Safe alternatives:\n"
        "  - Bracket the first character: pkill -f \"[s]erver.py --port 8000\"\n"
        "  - Anchor the pattern: pkill -f \"^/opt/venv/bin/python server.py\"\n"
        "  - Use `exec pkill -f ...` or kill by explicit PID.\n"
    ),
}


def main() -> int:
    try:
        data = read_payload()
        if data.get("tool_name") not in (None, "Bash"):
            return 0
        ti = data.get("tool_input")
        cmd = ti.get("command", "") if isinstance(ti, dict) else ""
        if not isinstance(cmd, str) or "ssh" not in cmd:
            return 0
        found = verdict(cmd)
        if found is None:
            return 0
        ov = any(OVERRIDE.search(c) for c in read_shell(cmd)[2])
    except Exception:  # noqa: BLE001
        return 0  # fail open

    log_event("ssh_payload_guard", "override" if ov else "deny", cmd[:160])
    if ov:
        return 0
    kind, _, what = found.partition(":")
    sys.stderr.write(
        MSG[kind].format(what=what)
        + "Rare legitimate case: add a top-level comment `# ssh-check: off <reason>`.\n"
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
