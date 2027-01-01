#!/usr/bin/env python3
"""Git destructive guard — PreToolUse hook on the Bash tool.

Blocks destructive git operations when targeting any repository listed in the
`GIT_GUARD_PROTECTED_DIRS` environment variable (colon-separated paths; safe
no-op when unset or empty). Designed for shared working trees where multiple
agents or sessions edit concurrently and a tree-wide reset, branch switch,
stash, or clean would silently discard another session's uncommitted work.

Blocked operations in protected repositories:
- `git reset --hard` (including unambiguous abbreviations; `--keep`/`--soft` pass)
- `git checkout` / `git switch` (any form except `--help`/`-h`)
- `git restore` (unless `--staged`/`-S` only, without `--worktree`/`-W`)
- `git stash` (any form except `list`, `show`, `create`)
- `git clean` with `-f`/`--force` (unless `-n`/`--dry-run` is also given)
- `git pull` / `git rebase` / `git merge` with `--autostash`

Directory resolution tracks `cd`, `pushd`, `git -C`, environment variable
expansions, command wrappers (`sudo`, `env`, `timeout`, `xargs`, `find -exec`),
nested `bash`/`sh`/`zsh -c`, `eval`, and shell-executed heredocs, then compares
`git rev-parse --show-toplevel` against the configured protected roots. Separate
git worktrees and throwaway clones resolve to distinct top levels and pass.

Override: append `# git-guard: off <reason>` outside quotes on the last line.
Fails open on any internal error. Optional JSONL audit log via `AGENT_GUARD_LOG`
(disabled by default).
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hook_io import log_event, read_payload  # noqa: E402
from shell_lex import lex, split_heredocs  # noqa: E402

OVERRIDE = re.compile(r"#\s*git-guard:\s*off\s+\S")

KEYWORDS = frozenset(
    (
        "then", "do", "else", "elif", "if", "while", "until", "!",
        "{", "}", "time", "command", "builtin", "exec", "nohup", "xargs",
    )
)
WRAP_ARGS = {
    "sudo": frozenset(("-u", "-g")),
    "nice": frozenset(("-n",)),
    "env": frozenset(("-u",)),
    "timeout": frozenset(),
    "gtimeout": frozenset(),
    "stdbuf": frozenset(),
    "ionice": frozenset(("-c", "-n")),
}


def _toplevel(directory: str, cache: dict[str, str | None]) -> str | None:
    """Return the canonical git repository top level of `directory`, memoized per call."""
    if directory in cache:
        return cache[directory]
    try:
        r = subprocess.run(
            ["git", "-C", directory, "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        cache[directory] = (
            os.path.realpath(r.stdout.strip())
            if r.returncode == 0 and r.stdout.strip()
            else None
        )
    except Exception:  # noqa: BLE001
        cache[directory] = None
    return cache[directory]


def get_protected_roots(
    raw_env: str | None = None,
    cache: dict[str, str | None] | None = None,
) -> set[str]:
    """Parse colon-separated `GIT_GUARD_PROTECTED_DIRS` into canonical repo roots."""
    val = os.environ.get("GIT_GUARD_PROTECTED_DIRS", "") if raw_env is None else raw_env
    if not val.strip():
        return set()
    top_cache = cache if cache is not None else {}
    roots: set[str] = set()
    for entry in val.split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        real = os.path.realpath(os.path.expanduser(entry))
        top = _toplevel(real, top_cache) if os.path.isdir(real) else None
        roots.add(top or real)
    return roots


def _danger(args: list[str]) -> str | None:
    """Inspect git subcommand args (global options removed); return description or None."""
    if not args or "--help" in args or "-h" in args:
        return None
    sub, rest = args[0], args[1:]
    if sub in ("pull", "rebase", "merge") and "--autostash" in rest:
        return f"git {sub} --autostash"
    if sub == "reset" and any(
        a == "--hard" or (a.startswith("--ha") and "--hard".startswith(a)) for a in rest
    ):
        return "git reset --hard"
    if sub in ("checkout", "switch"):
        return f"git {sub}"
    if sub == "restore":
        staged = any(a in ("--staged", "-S") for a in rest)
        if staged and not any(a in ("--worktree", "-W") for a in rest):
            return None
        return "git restore"
    if sub == "stash":
        if rest[:1] and rest[0] in ("list", "show", "create"):
            return None
        return "git stash" + (f" {rest[0]}" if rest else "")
    if sub == "clean":
        flags = [a for a in rest if a.startswith("-")]
        dry = any(
            a == "--dry-run" or (not a.startswith("--") and "n" in a[1:]) for a in flags
        )
        force = any(
            a.startswith("--for") or (not a.startswith("--") and "f" in a[1:])
            for a in flags
        )
        return "git clean -f" if force and not dry else None
    return None


def _strip_wrappers(words: list[str], vars_: dict[str, str]) -> list[str]:
    while words:
        if re.match(r"^\w+=", words[0]):
            k, _, v = words[0].partition("=")
            vars_[k] = v
            words = words[1:]
            continue
        if words[0] in KEYWORDS:
            words = words[1:]
            continue
        if re.match(r"^\d*(?:[<>]{1,2}|&>)", words[0]):
            words = words[1:] if re.search(r"[<>]\S", words[0]) else words[2:]
            continue
        if words[0] in WRAP_ARGS:
            takes = WRAP_ARGS[words[0]]
            words = words[1:]
            while words and (
                words[0].startswith("-")
                or re.match(r"^\w+=", words[0])
                or re.match(r"^[\d.]+[smhd]?$", words[0])
            ):
                words = words[2:] if words[0] in takes else words[1:]
            continue
        break
    return words


def _find_shell_c_index(words: list[str]) -> int | None:
    """Return index of `-c` (or combined short flag like `-lc`) in `words[1:-1]`."""
    for idx in range(1, len(words) - 1):
        w = words[idx]
        if w == "-c" or re.fullmatch(r"-[a-zA-Z]*c", w):
            return idx
    return None


def scan(
    text: str,
    cwd: str,
    protected_roots: set[str] | None = None,
    depth: int = 0,
    _top_cache: dict[str, str | None] | None = None,
) -> tuple[str, str] | None:
    """Return `(operation, target_dir)` for the first destructive git op in a
    protected directory, or None.
    """
    if depth > 3:
        return None
    cache = _top_cache if _top_cache is not None else {}
    roots = get_protected_roots(cache=cache) if protected_roots is None else protected_roots
    if not roots:
        return None

    text = text.replace("\\\n", " ")
    main_part, bodies = split_heredocs(text)
    for chunk in [main_part] + bodies:
        flat, strings = lex(chunk)
        here = cwd
        prev = cwd
        vars_: dict[str, str] = {}
        env = dict(os.environ)
        for seg in re.split(r"\n|;|&&|\|\||\||&|\$\(|\(|\)|`", flat):
            seg = re.sub(
                r"\x00(\d+)\x00",
                lambda m: shlex.quote(strings[int(m.group(1))]),
                seg,
            )
            seg = seg.rstrip().rstrip("\\")
            try:
                words = shlex.split(seg, comments=True)
            except ValueError:
                continue
            words = _strip_wrappers(words, vars_)
            if not words:
                continue
            env.update(vars_)

            def expand(val: str) -> str:
                return os.path.expanduser(
                    re.sub(
                        r"\$\{?(\w+)\}?",
                        lambda m: env.get(m.group(1), m.group(0)),
                        val,
                    )
                )

            name = os.path.basename(words[0])
            if name in ("bash", "sh", "zsh"):
                c_idx = _find_shell_c_index(words)
                if c_idx is not None:
                    hit = scan(words[c_idx + 1], here, roots, depth + 1, cache)
                    if hit:
                        return hit
                    continue
            if name == "eval":
                hit = scan(" ".join(words[1:]), here, roots, depth + 1, cache)
                if hit:
                    return hit
                continue
            if name in ("cd", "pushd"):
                args = [a for a in words[1:] if a not in ("-P", "-L", "-e", "-@")]
                if args[:1] == ["-"]:
                    target = prev
                elif args:
                    target = os.path.join(here, expand(args[0]))
                else:
                    target = os.path.expanduser("~")
                if os.path.isdir(target):
                    prev, here = here, target
                continue
            if name == "find" and "-exec" in words:
                words = words[words.index("-exec") + 1 :]
                name = os.path.basename(words[0]) if words else ""
            if name != "git":
                continue
            i = 1
            repo = here
            while i < len(words) and words[i].startswith("-"):
                if words[i] == "-C" and i + 1 < len(words):
                    repo = os.path.join(here, expand(words[i + 1]))
                    i += 2
                    continue
                if (
                    words[i] in ("-c", "--git-dir", "--work-tree", "--namespace")
                    and i + 1 < len(words)
                ):
                    i += 2
                    continue
                i += 1
            found = _danger(words[i:])
            if found and _toplevel(repo, cache) in roots:
                return found, repo
    return None


def main() -> int:
    try:
        data = read_payload()
        if data.get("tool_name") not in (None, "Bash"):
            return 0
        ti = data.get("tool_input")
        cmd = ti.get("command", "") if isinstance(ti, dict) else ""
        if not isinstance(cmd, str) or not cmd:
            return 0
        roots = get_protected_roots()
        if not roots:
            return 0
        cwd = data.get("cwd") or os.getcwd()
        hit = scan(cmd, cwd, protected_roots=roots)
        if hit is None:
            return 0
        last = cmd.rstrip("\n").split("\n")[-1]
        ov = bool(OVERRIDE.search(last)) and not any(
            OVERRIDE.search(x) for x in lex(last)[1]
        )
    except Exception:  # noqa: BLE001
        return 0  # fail open

    log_event("git_destructive_guard", "override" if ov else "deny", cmd[:160])
    if ov:
        return 0
    sys.stderr.write(
        f"git_destructive_guard: `{hit[0]}` in protected repository ({hit[1]}) "
        "could discard or hide uncommitted work in a shared working tree.\n"
        "Safe alternatives:\n"
        "  - Edit your specific file back or inspect `git diff` / `git show HEAD:<path>`\n"
        "  - Use a separate git worktree or throwaway clone for destructive tests\n"
        "  - Rare legitimate case: end the command with `# git-guard: off <reason>`.\n"
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
