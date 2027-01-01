#!/usr/bin/env python3
"""Protected file guard — fail-closed PreToolUse hook for Write/Edit/MultiEdit/NotebookEdit.

Prevents coding agents from silently editing or bloating resident instruction
files (e.g., `CLAUDE.md`, `AGENTS.md`, `SKILL.md`, `MEMORY.md`) until an
explicit per-session unlock marker is present.

Why this guard FAILS CLOSED (unlike shell-command guards):
Shell guards inspect arbitrary command text where false positives wedge normal
work, so they fail open on unmodeled syntax or internal errors. This guard tests
membership against an explicit, closed pattern list (`PROTECTED_FILES_LIST`).
If the policy list is missing, unreadable, or empty, allowing edits silently
turns the gate into decoration. Therefore, on list errors it refuses edits to
instruction-like filenames while still allowing unrelated source edits.

Pattern list syntax (`.gitignore`-style):
- One glob per line (matched against absolute path, canonical realpath, and
  project-relative path).
- `#` starts a comment; blank lines are ignored.
- `!pattern` is a negation carve-out that overrides ALL positive patterns.

Environment variables:
- `PROTECTED_FILES_LIST`: path to the pattern list (falls back to `<root>/.protected-files`)
- `PROTECTED_FILES_ROOT`: project root for relative-path matching (defaults to payload `cwd` or os.getcwd())
- `PROTECTED_FILES_UNLOCK_MARKER`: explicit unlock marker file path
- `PROTECTED_FILES_MARKER_DIR`: directory for per-session markers (defaults to tempdir)
- `AGENT_SESSION_ID` / `CLAUDE_CODE_SESSION_ID`: session key for per-session unlock marker
- `PROTECTED_FILE_EDIT_OK=1`: explicit one-command escape hatch
- `AGENT_GUARD_LOG`: optional JSONL audit log path (disabled by default)

CLI helpers (in addition to stdin PreToolUse hook mode):
    python3 protected_file_guard.py --unlock
    python3 protected_file_guard.py --lock
    python3 protected_file_guard.py --check path/to/file
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hook_io import log_event, read_payload  # noqa: E402

FILE_EDIT_TOOLS = frozenset(("Write", "Edit", "MultiEdit", "NotebookEdit"))

FALLBACK_PROTECTED_BASENAMES = frozenset(
    (
        "CLAUDE.md",
        "AGENTS.md",
        "SKILL.md",
        "MEMORY.md",
        "INSTRUCTIONS.md",
        ".cursorrules",
        "copilot-instructions.md",
    )
)

DENY_LOCKED = """Protected file edit blocked — unlock this session first, then retry.

{tool} -> {path}

This path matches the protected-file policy ({list_path}). Resident instruction
and configuration files are loaded into agent context on every session, so edits
require an explicit unlock step.

To unlock for this session:
    touch {marker}
    # or: python3 protected_file_guard.py --unlock

One-command escape hatch:
    PROTECTED_FILE_EDIT_OK=1 <command>"""

DENY_NO_LIST = """Protected file guard cannot load its policy list — failing closed.

{tool} -> {path}
list: {list_path}
error: {why}

This guard fails closed on instruction-like filenames when its pattern list is
missing, unreadable, or empty. Configure PROTECTED_FILES_LIST (or create
`.protected-files`), or set PROTECTED_FILE_EDIT_OK=1 for a single override."""


def marker_path() -> str:
    """Return the per-session unlock marker path."""
    explicit = os.environ.get("PROTECTED_FILES_UNLOCK_MARKER", "").strip()
    if explicit:
        return os.path.expanduser(explicit)
    raw_sid = (
        os.environ.get("AGENT_SESSION_ID")
        or os.environ.get("CLAUDE_CODE_SESSION_ID")
        or "default"
    )
    safe_sid = re.sub(r"[^A-Za-z0-9_.-]", "_", raw_sid) or "default"
    marker_dir = os.environ.get("PROTECTED_FILES_MARKER_DIR", "").strip() or tempfile.gettempdir()
    return os.path.join(marker_dir, f"protected_files_unlocked_{safe_sid}")


def resolve_list_path(root: str) -> str:
    """Resolve the policy list path from PROTECTED_FILES_LIST or `<root>/.protected-files`."""
    configured = os.environ.get("PROTECTED_FILES_LIST", "").strip()
    if configured:
        return os.path.expanduser(configured)
    return os.path.join(root, ".protected-files")


def load_patterns(path: str) -> tuple[list[str], list[str]]:
    """Load `(positives, negations)` from `path`. Raises on unreadable or empty lists."""
    pos: list[str] = []
    neg: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("!"):
                pat = line[1:].strip()
                if pat:
                    neg.append(pat)
            else:
                pos.append(line)
    if not pos:
        raise ValueError("protected-files list contains no positive patterns")
    return pos, neg


def _candidate_paths(path: str, root: str) -> set[str]:
    """Generate normalized, absolute, canonical, and root-relative spellings of `path`."""
    cands: set[str] = {path, os.path.normpath(path)}
    abs_path = path if os.path.isabs(path) else os.path.join(root, path)
    norm_abs = os.path.normpath(abs_path)
    real = os.path.realpath(norm_abs)
    cands.add(norm_abs)
    cands.add(real)
    roots = {os.path.normpath(root), os.path.realpath(root)}
    for base in roots:
        prefix = base.rstrip(os.sep) + os.sep
        for c in (norm_abs, real):
            if c.startswith(prefix):
                cands.add(c[len(prefix) :])
    return cands


def is_protected(path: str, pos: list[str], neg: list[str], root: str = "") -> bool:
    """Return True if `path` matches a positive pattern and no negation pattern.

    Negations (`!`) strictly override all positive patterns regardless of order.
    """
    effective_root = root or os.environ.get("PROTECTED_FILES_ROOT") or os.getcwd()
    cands = _candidate_paths(path, effective_root)
    for pat in neg:
        for c in cands:
            if fnmatch.fnmatch(c, pat) or fnmatch.fnmatch("/" + c, pat):
                return False
    return any(fnmatch.fnmatch(c, p) for c in cands for p in pos)


def emit_deny(reason: str) -> int:
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
        )
    )
    return 0


def _cli(argv: list[str]) -> int:
    if argv[0] == "--unlock":
        mp = marker_path()
        os.makedirs(os.path.dirname(mp) or ".", exist_ok=True)
        with open(mp, "a", encoding="utf-8"):
            pass
        print(mp)
        return 0
    if argv[0] == "--lock":
        mp = marker_path()
        try:
            os.remove(mp)
        except FileNotFoundError:
            pass
        return 0
    if argv[0] == "--check" and len(argv) == 2:
        root = os.environ.get("PROTECTED_FILES_ROOT") or os.getcwd()
        lp = resolve_list_path(root)
        try:
            pos, neg = load_patterns(lp)
        except Exception as e:  # noqa: BLE001
            if os.path.basename(argv[1]) in FALLBACK_PROTECTED_BASENAMES:
                sys.stderr.write(f"protected (fail-closed, list error: {e})\n")
                return 2
            return 0
        if is_protected(argv[1], pos, neg, root=root) and not os.path.exists(marker_path()):
            sys.stderr.write(f"protected: {argv[1]}\n")
            return 2
        return 0
    sys.stderr.write("usage: protected_file_guard.py [--unlock | --lock | --check <path>]\n")
    return 2


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args:
        return _cli(args)

    if os.environ.get("PROTECTED_FILE_EDIT_OK") == "1":
        return 0

    payload = read_payload()
    tool = payload.get("tool_name") or ""
    if tool not in FILE_EDIT_TOOLS:
        return 0

    ti = payload.get("tool_input")
    if not isinstance(ti, dict):
        return 0
    path = ti.get("file_path") or ti.get("notebook_path") or ""
    if not isinstance(path, str) or not path:
        return 0

    root = (
        os.environ.get("PROTECTED_FILES_ROOT", "").strip()
        or (payload.get("cwd") if isinstance(payload.get("cwd"), str) else "")
        or os.getcwd()
    )
    list_path = resolve_list_path(root)

    try:
        pos, neg = load_patterns(list_path)
    except Exception as e:  # noqa: BLE001
        if os.path.basename(path) in FALLBACK_PROTECTED_BASENAMES:
            log_event("protected_file_guard", "deny_no_list", path)
            return emit_deny(
                DENY_NO_LIST.format(
                    tool=tool,
                    path=path,
                    list_path=list_path,
                    why=f"{type(e).__name__}: {e}",
                )
            )
        return 0

    if not is_protected(path, pos, neg, root=root):
        return 0

    mp = marker_path()
    if os.path.exists(mp):
        return 0

    log_event("protected_file_guard", "deny", path)
    return emit_deny(
        DENY_LOCKED.format(tool=tool, path=path, list_path=list_path, marker=mp)
    )


if __name__ == "__main__":
    raise SystemExit(main())
