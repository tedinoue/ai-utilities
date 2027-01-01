#!/usr/bin/env python3
"""Deterministic, pure-stdlib shell lexers shared by agent PreToolUse guards.

Provides two complementary views of POSIX shell input:

1. Placeholder lexing (`lex`, `split_heredocs`, `reads_other_language`):
   Replaces quoted strings with NUL-delimited placeholders so structural scanners
   only inspect unquoted command syntax and shell-executed heredoc bodies, while
   ignoring prose inside quotes or non-shell heredocs (e.g., Python/Perl/data).

2. Word-and-segment parsing (`read_shell`, `command_words`):
   Splits shell input into simple commands with quote-stripped words, per-word
   quote-kind sets (`'`, `"`, `bare`), heredoc bodies with completion flags, and
   top-level comments. Used when a guard needs to reconstruct exact remote
   payloads (including adjacent quote splices such as `'...'\\''...'`).
"""
from __future__ import annotations

import os
import re

PH = "\x00{}\x00"

INTERP_CMD = re.compile(r"^(?:python[0-9.]*|pypy3?|perl|ruby|node)$")
SSH_OPTS_WITH_ARG = frozenset("BbcDEeFIiJLlmOoPpQRSWw")
SEP = re.compile(r"\|\||&&|[;|&\n]")
SHELL_CMD = re.compile(r"(?:^|[\s|;&(/])(?:ba|z|da|k|fi)?sh(?=[\s;|&)]|$)")
SHELL_FEED = re.compile(
    r"(?:^|[\s|;&(/])(?:(?:ba|z|da)?sh|ssh|python[0-9.]*|perl|ruby|node)(?=\s|$)"
)
SIMPLE_WRAP_WORDS = frozenset(("env", "command", "time", "nice", "exec", "sudo", "stdbuf"))

SEPS = (";", "&&", "||", "|&", "|", "&", "(", ")")
LEAD = frozenset(
    (
        "if", "then", "else", "elif", "do", "while", "until", "!",
        "{", "}", "time", "nohup", "command", "builtin", "noglob",
    )
)
WRAP_ARG = {
    "timeout": 1,
    "gtimeout": 1,
    "nice": 0,
    "env": 0,
    "sudo": 0,
    "stdbuf": 0,
    "setsid": 0,
}
WRAP_VALUE_FLAGS = {
    "timeout": frozenset(("-k", "-s", "--signal", "--kill-after")),
    "gtimeout": frozenset(("-k", "-s", "--signal", "--kill-after")),
    "nice": frozenset(("-n",)),
    "sudo": frozenset(("-u", "-g", "-h", "-p")),
    "env": frozenset(("-u", "-C", "-S")),
}
PLAIN = re.compile(r"[^'\"\\#\s<;&|()]+")


def lex(cmd: str) -> tuple[str, list[str]]:
    """Split shell text into unquoted text (with placeholders) and quoted strings.

    Unquoted `#` comments are replaced with spaces so downstream scanners never
    confuse comment prose with executed commands.
    """
    out: list[str] = []
    strings: list[str] = []
    i = 0
    n = len(cmd)
    while i < n:
        c = cmd[i]
        if c == "\\" and i + 1 < n:
            out.append(cmd[i : i + 2])
            i += 2
            continue
        if c == "'":
            j = cmd.find("'", i + 1)
            j = n if j < 0 else j
            strings.append(cmd[i + 1 : j])
            out.append(PH.format(len(strings) - 1))
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            buf: list[str] = []
            while j < n and cmd[j] != '"':
                if cmd[j] == "\\" and j + 1 < n:
                    buf.append(cmd[j + 1])
                    j += 2
                    continue
                buf.append(cmd[j])
                j += 1
            strings.append("".join(buf))
            out.append(PH.format(len(strings) - 1))
            i = j + 1
            continue
        if c == "#" and (i == 0 or cmd[i - 1] in " \t\n;&|("):
            j = cmd.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out), strings


def _simple_command_words(seg: str) -> list[str]:
    words = seg.split()
    while words and (re.fullmatch(r"\w+=\S*", words[0]) or words[0] in SIMPLE_WRAP_WORDS):
        words = words[1:]
    return words


def _is_interp(words: list[str]) -> bool:
    """True if python/perl/ruby/node is invoked to read its program from stdin."""
    return (
        bool(words)
        and bool(INTERP_CMD.match(os.path.basename(words[0])))
        and not any(a in ("-c", "-e") for a in words[1:])
    )


def reads_other_language(line: str) -> bool:
    """True when the heredoc on `line` is program text for a non-shell interpreter.

    Examples: `python3 - <<EOF`, `/opt/venv/bin/python - <<'EOF' 2>&1 | grep x`,
    `ssh host python3 - <<PY`, `ssh host 'cd app && python3 -' <<PY`.
    Returns False whenever unsure or when a shell runs downstream of the heredoc.
    """
    flat, strings = lex(line)
    k = flat.find("<<")
    if k < 0:
        return False
    seg = SEP.split(flat[:k])[-1]
    m = SEP.search(flat[k:])
    if m and SHELL_CMD.search(flat[k + m.start() :]):
        return False
    words = _simple_command_words(seg)
    if not words:
        return False
    if _is_interp(words):
        return True
    if os.path.basename(words[0]) != "ssh":
        return False
    j = 1
    while j < len(words) and words[j].startswith("-"):
        j += 2 if (len(words[j]) == 2 and words[j][1] in SSH_OPTS_WITH_ARG) else 1
    remote = words[j + 1 :]
    if not remote:
        return False
    text = " ".join(
        re.sub(r"\x00(\d+)\x00", lambda q: strings[int(q.group(1))], t) for t in remote
    )
    parts = [x for x in SEP.split(lex(text)[0]) if x.strip()]
    return bool(parts) and _is_interp(_simple_command_words(parts[-1]))


def split_heredocs(cmd: str) -> tuple[str, list[str]]:
    """Return (command without heredoc bodies, list of shell-executed heredoc bodies).

    Heredoc bodies feeding text files (`cat > f`) or non-shell interpreters
    (`python3 - <<'EOF'`) are omitted from the executed list. If a heredoc
    terminator never appears, its trailing lines remain in the main command so
    malformed or non-heredoc `<<` constructs never hide subsequent commands.
    """
    lines = cmd.split("\n")
    keep: list[str] = []
    run: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        keep.append(line)
        m = re.search(r"(?<!<)<<(-?)\s*(['\"]?)([A-Za-z_]\w*)\2(?!\w)", line)
        if m:
            dash = m.group(1) == "-"
            tag = m.group(3)
            body: list[str] = []
            i += 1
            while i < len(lines) and (lines[i].lstrip("\t") if dash else lines[i]) != tag:
                body.append(lines[i])
                i += 1
            if i >= len(lines):
                keep.extend(body)
            elif SHELL_FEED.search(lex(line)[0]) and not reads_other_language(line):
                run.append("\n".join(body))
            if i < len(lines):
                keep.append(lines[i])
        i += 1
    return "\n".join(keep), run


def read_shell(
    text: str,
) -> tuple[
    list[list[tuple[str, frozenset[str]]]],
    list[tuple[int, str, bool, bool, str, bool]],
    list[str],
]:
    """Parse shell text into `(segments, heredocs, comments)`.

    - segments: simple commands, each a list of `(word_value, quote_kinds)` with
      quotes removed and adjacent quote splices joined.
    - heredocs: tuples of `(segment_index, tag, tag_quoted, dash, body, complete)`.
    - comments: list of top-level `# ...` comment strings.
    """
    segs: list[list[tuple[str, frozenset[str]]]] = [[]]
    heres: list[tuple[int, str, bool, bool, str, bool]] = []
    comments: list[str] = []
    word: list[str] | None = None
    kinds: set[str] = set()
    i = 0
    n = len(text)
    pending: list[tuple[int, str, bool, bool]] = []

    def end_word() -> None:
        nonlocal word, kinds
        if word is not None:
            segs[-1].append(("".join(word), frozenset(kinds)))
        word = None
        kinds = set()

    def end_seg() -> None:
        end_word()
        if segs[-1]:
            segs.append([])

    def add(piece: str, kind: str) -> None:
        nonlocal word
        if word is None:
            word = []
        word.append(piece)
        kinds.add(kind)

    while i < n:
        c = text[i]
        if c == "'":
            j = text.find("'", i + 1)
            j = n if j < 0 else j
            add(text[i + 1 : j], "'")
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            buf: list[str] = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n and text[j + 1] in '"\\$`\n':
                    if text[j + 1] != "\n":
                        buf.append(text[j + 1])
                    j += 2
                    continue
                buf.append(text[j])
                j += 1
            add("".join(buf), '"')
            i = j + 1
            continue
        if c == "\\" and i + 1 < n:
            if text[i + 1] != "\n":
                add(text[i + 1], "bare")
            i += 2
            continue
        if c == "#" and word is None:
            j = text.find("\n", i)
            j = n if j < 0 else j
            comments.append(text[i:j])
            i = j
            continue
        if c in " \t":
            end_word()
            i += 1
            continue
        if c == "\n":
            end_seg()
            i += 1
            for si, tag, tq, dash in pending:
                body: list[str] = []
                complete = False
                while i < n:
                    j = text.find("\n", i)
                    j = n if j < 0 else j
                    line = text[i:j]
                    i = j + 1
                    if (line.lstrip("\t") if dash else line) == tag:
                        complete = True
                        break
                    body.append(line)
                cleaned = "\n".join(ln.lstrip("\t") if dash else ln for ln in body)
                heres.append((si, tag, tq, dash, cleaned, complete))
            pending = []
            continue
        if text.startswith("<<<", i):
            add("<<<", "bare")
            i += 3
            continue
        if text.startswith("<<", i):
            m = re.match(r"<<(-?)[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2", text[i:])
            if m:
                end_word()
                segs[-1].append(("<<" + m.group(3), frozenset()))
                pending.append(
                    (len(segs) - 1, m.group(3), bool(m.group(2)), bool(m.group(1)))
                )
                i += m.end()
                continue
        sep = next((s for s in SEPS if text.startswith(s, i)), None)
        if sep and not (
            sep == "&"
            and ((word and word[-1].endswith((">", "<"))) or text.startswith("&>", i))
        ):
            end_seg()
            i += len(sep)
            continue
        m = PLAIN.match(text, i)
        if m and m.end() > i:
            add(m.group(0), "bare")
            i = m.end()
            continue
        add(c, "bare")
        i += 1

    end_seg()
    for si, tag, tq, dash in pending:
        heres.append((si, tag, tq, dash, "", False))
    return [s for s in segs if s], heres, comments


def command_words(seg: list[tuple[str, frozenset[str]]]) -> list[str]:
    """Return words of a simple command starting at the executable.

    Strips leading `VAR=val` assignments, shell control keywords, and common
    wrapper utilities (`timeout`, `nice`, `env`, `sudo`, `stdbuf`, `setsid`).
    """
    words = [w for w, _ in seg]
    while words:
        w = words[0]
        if re.fullmatch(r"[A-Za-z_]\w*=.*", w, re.S) or w in LEAD:
            words = words[1:]
            continue
        base = os.path.basename(w)
        if base in WRAP_ARG:
            words = words[1:]
            while words and words[0].startswith("-"):
                flag = words.pop(0)
                if flag in WRAP_VALUE_FLAGS.get(base, ()) and words:
                    words = words[1:]
            words = words[WRAP_ARG[base] :]
            continue
        break
    return words
