#!/usr/bin/env python3
"""tool_fts.py — Pure-stdlib SQLite FTS5 tool-output indexer (Context Mode pattern).

Keeps bulky tool outputs (> threshold) out of live LLM context windows by chunking and
indexing them into a local SQLite FTS5 database (BM25 + Porter stemming, zero third-party
dependencies) and returning a compact head/tail/outline preview + `ref_id`. The agent
queries only the exact snippets it needs via `search(ref_id, query)` or
`search(ref_id, chunk=N)`.

Usable directly as a Python library, as a standalone CLI, or wrapped behind an MCP server.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
import uuid

DEFAULT_THRESHOLD = 4000
MAX_CHUNK_CHARS = 1200
PREVIEW_HEAD = 700
PREVIEW_TAIL = 500
DEFAULT_DB_PATH = "~/.cache/ctx_fts/store.db"

_HEADING_RE = re.compile(r"^(?:#{1,6}\s+\S|===\s*\S|---\s*\S|def\s+\w+|class\s+\w+)")
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_FTS_KEYWORDS = frozenset({"AND", "OR", "NOT", "NEAR"})


def default_db_path() -> str:
    """Resolve the default SQLite store path from CTX_FTS_DB or ~/.cache/ctx_fts/store.db."""
    return os.path.expanduser(os.environ.get("CTX_FTS_DB") or DEFAULT_DB_PATH)


def _chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[tuple[str, str]]:
    """Split text into (heading, body) chunks preserving headings and line boundaries."""
    lines = text.splitlines()
    chunks: list[tuple[str, str]] = []
    cur_heading = ""
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            chunks.append((cur_heading, "\n".join(buf)))
            buf = []
            buf_len = 0

    for line in lines:
        is_hdr = bool(_HEADING_RE.match(line))
        if is_hdr and buf_len > 200:
            flush()
        if is_hdr:
            cur_heading = line.strip()[:120]
        if buf_len + len(line) + 1 > max_chars and buf:
            flush()
        buf.append(line)
        buf_len += len(line) + 1
    flush()
    return chunks or [("", text)]


def _sanitize_fts_query(q: str) -> str:
    """Turn arbitrary search text into a safe FTS5 query (quote operators and punctuation)."""
    tokens = _FTS_TOKEN_RE.findall(q or "")
    if not tokens:
        return ""
    out: list[str] = []
    for tok in tokens[:12]:
        if any(c in tok for c in ".:-/") or tok in _FTS_KEYWORDS:
            out.append(f'"{tok}"')
        else:
            out.append(tok)
    return " ".join(out)


class ToolOutputStore:
    def __init__(self, db_path: str | None = None):
        self.db_path = os.path.expanduser(db_path or default_db_path())
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=5.0)
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self) -> None:
        with closing(self._conn()) as c:
            with c:
                c.execute("PRAGMA journal_mode=WAL")
                c.execute(
                    "CREATE TABLE IF NOT EXISTS refs ("
                    "ref_id TEXT PRIMARY KEY, tool_name TEXT, created_at REAL, "
                    "total_chars INTEGER, total_lines INTEGER, chunk_count INTEGER)"
                )
                c.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
                    "ref_id UNINDEXED, chunk_idx UNINDEXED, heading, body, tokenize='porter unicode61')"
                )

    def index(self, text: str, tool_name: str = "", max_chunk_chars: int = MAX_CHUNK_CHARS) -> dict:
        ref_id = uuid.uuid4().hex[:8]
        chunks = _chunk_text(text, max_chars=max_chunk_chars)
        total_lines = text.count("\n") + 1
        with closing(self._conn()) as c:
            with c:
                c.execute(
                    "INSERT INTO refs (ref_id, tool_name, created_at, total_chars, total_lines, chunk_count) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (ref_id, tool_name, time.time(), len(text), total_lines, len(chunks)),
                )
                c.executemany(
                    "INSERT INTO chunks_fts (ref_id, chunk_idx, heading, body) VALUES (?, ?, ?, ?)",
                    [(ref_id, i, h, b) for i, (h, b) in enumerate(chunks)],
                )
        headings: list[str] = []
        seen_h: set[str] = set()
        for h, _ in chunks:
            if h and h not in seen_h:
                seen_h.add(h)
                headings.append(h)
            if len(headings) >= 6:
                break
        head = text[:PREVIEW_HEAD].rstrip()
        tail = text[-PREVIEW_TAIL:].lstrip() if len(text) > PREVIEW_HEAD + PREVIEW_TAIL else ""
        outline = ("Headings: " + " | ".join(headings) + "\n") if headings else ""
        preview = (
            f"[Indexed {tool_name or 'tool'} output: {len(text):,} chars, {total_lines:,} lines, "
            f"{len(chunks)} chunks -> ref_id={ref_id}]\n"
            f"{outline}"
            f"--- head ---\n{head}\n"
            + (f"--- tail ---\n{tail}\n" if tail else "")
            + f'[Query indexed output with SearchOutput(ref_id="{ref_id}", query="...") or chunk=0..{len(chunks)-1}]'
        )
        return {
            "ref_id": ref_id,
            "total_chars": len(text),
            "total_lines": total_lines,
            "chunk_count": len(chunks),
            "preview": preview,
        }

    def search(self, ref_id: str, query: str = "", limit: int = 5, chunk: int | None = None) -> dict:
        rid = (ref_id or "").strip()
        with closing(self._conn()) as c:
            meta = c.execute("SELECT * FROM refs WHERE ref_id = ?", (rid,)).fetchone()
            if meta is None:
                return {"ok": False, "error": f"unknown ref_id {rid!r}"}
            if chunk is not None:
                row = c.execute(
                    "SELECT chunk_idx, heading, body FROM chunks_fts WHERE ref_id = ? AND chunk_idx = ?",
                    (rid, int(chunk)),
                ).fetchone()
                if row is None:
                    return {
                        "ok": False,
                        "error": f"chunk {chunk} out of range (0..{meta['chunk_count']-1})",
                    }
                return {
                    "ok": True,
                    "ref_id": rid,
                    "chunk_count": meta["chunk_count"],
                    "matches": [{"chunk": row["chunk_idx"], "heading": row["heading"], "body": row["body"]}],
                }
            clamped_limit = max(1, min(int(limit), 10))
            fts_q = _sanitize_fts_query(query)
            if not fts_q:
                rows = c.execute(
                    "SELECT chunk_idx, heading, body FROM chunks_fts WHERE ref_id = ? LIMIT ?",
                    (rid, clamped_limit),
                ).fetchall()
            else:
                try:
                    rows = c.execute(
                        "SELECT chunk_idx, heading, body FROM chunks_fts "
                        "WHERE ref_id = ? AND chunks_fts MATCH ? "
                        "ORDER BY bm25(chunks_fts, 5.0, 1.0) LIMIT ?",
                        (rid, fts_q, clamped_limit),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = c.execute(
                        "SELECT chunk_idx, heading, body FROM chunks_fts "
                        "WHERE ref_id = ? AND (body LIKE ? OR heading LIKE ?) LIMIT ?",
                        (rid, f"%{query}%", f"%{query}%", clamped_limit),
                    ).fetchall()
            return {
                "ok": True,
                "ref_id": rid,
                "query": query,
                "chunk_count": meta["chunk_count"],
                "matches": [
                    {"chunk": r["chunk_idx"], "heading": r["heading"], "body": r["body"]}
                    for r in rows
                ],
            }


def maybe_offload(
    text: str,
    tool_name: str,
    db_path: str | None = None,
    threshold: int = DEFAULT_THRESHOLD,
) -> tuple[str, str | None]:
    """If len(text) > threshold, index into SQLite FTS5 and return (compact_preview, ref_id); else (text, None)."""
    if not isinstance(text, str) or len(text) <= threshold:
        return text, None
    info = ToolOutputStore(db_path).index(text, tool_name=tool_name)
    return info["preview"], info["ref_id"]


def run_command(
    command: str,
    db_path: str | None = None,
    cwd: str = "",
    timeout: int = 60,
    threshold: int = DEFAULT_THRESHOLD,
) -> str:
    """Run a shell command in its own process group and offload output above threshold."""
    clamped_timeout = max(1, min(int(timeout), 300))
    clamped_threshold = max(500, int(threshold))
    workdir = os.path.expanduser(cwd) if cwd else os.path.expanduser(os.environ.get("CTX_FTS_CWD") or os.getcwd())
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=clamped_timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=2)
        except Exception:
            pass
        return f"[error] command timed out after {clamped_timeout}s"

    combined = stdout or ""
    if stderr:
        if combined:
            combined += "\n--- stderr ---\n"
        combined += stderr
    full = f"[exit {proc.returncode}]\n{combined}"
    out, _ = maybe_offload(full, "ctx_run", db_path, threshold=clamped_threshold)
    return out


SCHEMA = {
    "type": "function",
    "function": {
        "name": "SearchOutput",
        "description": (
            "Search or read chunks from a large indexed tool output (`ref_id=...`) using local SQLite FTS5 "
            "(BM25 + Porter stemming), without re-running the original command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ref_id": {"type": "string", "description": "The ref_id shown in the indexed output preview."},
                "query": {"type": "string", "description": "Keywords to search inside the indexed output."},
                "chunk": {"type": "integer", "description": "Optional 0-based chunk index to read verbatim."},
                "limit": {"type": "integer", "description": "Max matching chunks to return (default 5, max 10)."},
            },
            "required": ["ref_id"],
        },
    },
}


def tool(args: dict, db_path: str | None = None) -> str:
    if not isinstance(args, dict):
        return json.dumps({"ok": False, "error": "SearchOutput expects a JSON object"})
    res = ToolOutputStore(db_path).search(
        ref_id=str(args.get("ref_id") or ""),
        query=str(args.get("query") or ""),
        limit=int(args.get("limit") or 5),
        chunk=args.get("chunk"),
    )
    return json.dumps(res, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tool_fts.py",
        description="Local SQLite FTS5 tool-output indexer and search CLI (Context Mode pattern).",
    )
    parser.add_argument("--db", default="", help=f"SQLite DB path (overrides CTX_FTS_DB; default {DEFAULT_DB_PATH})")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Index a file or stdin into the FTS5 store.")
    p_idx.add_argument("--file", default="", help="File path to index (reads stdin if omitted).")
    p_idx.add_argument("--name", default="", help="Label for the indexed source.")
    p_idx.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD, help="Offload threshold in chars (default 4000).")
    p_idx.add_argument("--force", action="store_true", help="Always index regardless of threshold.")

    p_srch = sub.add_parser("search", help="Search or inspect chunks for an indexed ref_id.")
    p_srch.add_argument("ref_id", help="Reference ID from an indexed preview.")
    p_srch.add_argument("--query", default="", help="BM25/Porter search query.")
    p_srch.add_argument("--chunk", type=int, default=None, help="0-based chunk index to read verbatim.")
    p_srch.add_argument("--limit", type=int, default=5, help="Max chunks to return (1..10).")

    p_run = sub.add_parser("run", help="Run a shell command and offload large output.")
    p_run.add_argument("command", help="Shell command string to execute.")
    p_run.add_argument("--cwd", default="", help="Working directory (overrides CTX_FTS_CWD).")
    p_run.add_argument("--timeout", type=int, default=60, help="Timeout in seconds (1..300).")
    p_run.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD, help="Offload threshold in chars (min 500).")

    ns = parser.parse_args(argv)
    db_path = ns.db or default_db_path()

    if ns.cmd == "index":
        if ns.file:
            p = os.path.expanduser(ns.file)
            if not os.path.isfile(p):
                print(f"[error] file not found: {p}", file=sys.stderr)
                return 1
            with open(p, encoding="utf-8", errors="replace") as f:
                text = f.read()
            label = ns.name or os.path.basename(p)
        else:
            text = sys.stdin.read()
            label = ns.name or "stdin"
        if ns.force:
            info = ToolOutputStore(db_path).index(text, tool_name=label)
            print(info["preview"])
        else:
            out, _ = maybe_offload(text, label, db_path, threshold=max(500, ns.threshold))
            print(out)
        return 0

    if ns.cmd == "search":
        print(tool({"ref_id": ns.ref_id, "query": ns.query, "chunk": ns.chunk, "limit": ns.limit}, db_path))
        return 0

    if ns.cmd == "run":
        print(run_command(ns.command, db_path=db_path, cwd=ns.cwd, timeout=ns.timeout, threshold=ns.threshold))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
