# Context-Mode Tool-Output Indexing (`ctx-fts-mcp`): Local SQLite FTS5 Offloading for AI Agents

## 1. Problem Statement: The Context Mode Pattern

Tool-using AI agents routinely execute commands and inspect files whose outputs span tens or hundreds of kilobytes: verbose test suites, compiler diagnostics, container logs, recursive diffs, and multi-megabyte JSON or CSV dumps. Passing raw tool output straight into a live conversation creates three compounding failure modes:

1. **Context window exhaustion:** A few unfiltered test runs or log reads consume tens of thousands of tokens, forcing premature compaction and displacing earlier task state.
2. **Attention dilution ("lost in the middle"):** Even when the raw output fits within the model's context limit, burying a three-line stack trace inside 80 KB of routine `INFO` lines degrades recall and increases token cost on every subsequent turn.
3. **Flawed naive mitigations:**
   - **Hard head/tail truncation** discards the middle of the output permanently — forcing the agent to re-run expensive or non-idempotent commands with narrower `grep` pipelines.
   - **LLM-based output summarization** adds inference latency, secondary token cost, hallucination risk on exact error codes/paths, and an indirect prompt-injection surface when summarizing untrusted logs.

**Context Mode** solves this deterministically at the tool boundary:

- Outputs at or below `threshold` (default `4,000` characters) pass through **verbatim** with zero overhead.
- Outputs above `threshold` are chunked along structural boundaries, indexed locally into **SQLite FTS5** with Porter stemming and BM25 ranking, and replaced in the LLM's context by a **compact ~1.5 KB preview** (metadata header, extracted heading outline, head snippet, tail snippet, and a `ref_id`).
- The agent retrieves only the relevant slices on demand via `ctx_search(ref_id, query)` or reads sequential slices verbatim via `ctx_search(ref_id, chunk=N)` — without ever re-running the original command.

---

## 2. Storage Schema & Cross-Language Contract

Both the Go MCP server (`go/cmd/ctx-fts-mcp`) and the pure-stdlib Python library (`python/tool_fts.py`) read and write the exact same SQLite database schema, allowing mixed runtimes to share a cache seamlessly.

### Database configuration

- **Default path:** `~/.cache/ctx_fts/store.db` (override via `--db` or `CTX_FTS_DB`; parent directories are created on startup).
- **Concurrency:** `PRAGMA journal_mode=WAL` plus a `5,000 ms` SQLite busy timeout (`sqlite3_busy_timeout` / `sqlite3.connect(..., timeout=5.0)`). Every `index()` call writes `refs` and all `chunks_fts` rows inside a single atomic transaction (`BEGIN IMMEDIATE ... COMMIT` in Go; context-managed transaction in Python).
- **Zero third-party dependencies:** The Go implementation links directly against the system `libsqlite3` via a minimal ~300-line CGo wrapper (`internal/sqlite`) with per-handle mutex serialization; the Python implementation uses the standard library's `sqlite3` module.

### Tables

```sql
CREATE TABLE IF NOT EXISTS refs (
    ref_id      TEXT PRIMARY KEY,
    tool_name   TEXT,
    created_at  REAL,
    total_chars INTEGER,
    total_lines INTEGER,
    chunk_count INTEGER
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    ref_id    UNINDEXED,
    chunk_idx UNINDEXED,
    heading,
    body,
    tokenize = 'porter unicode61'
);
```

- `ref_id` is an 8-character lowercase hex identifier (32 bits of cryptographic/UUID randomness), short enough for models to copy reliably into follow-up tool calls.
- `ref_id` and `chunk_idx` are marked `UNINDEXED` so they participate in exact equality filters (`WHERE ref_id = ?`) without polluting full-text term statistics or BM25 column lengths.
- `tokenize = 'porter unicode61'` provides case-insensitive Unicode tokenization with English morphological stemming (`connections` matches `connection`; `migrating` matches `migration`).

---

## 3. Heading-Aware Chunking & Preview Synthesis

Fixed-size byte slicing cuts mid-line and splits section headers from the log lines or code definitions beneath them. `ctx-fts-mcp` uses a single-pass, line-oriented chunker with structural heading detection.

### Line normalization & heading grammar

1. Normalize `\r\n` and `\r` to `\n` and split into lines (stripping a single trailing empty line if the input ends with `\n`).
2. A line is recognized as a section heading if it matches:
   ```regex
   ^(?:#{1,6}\s+\S|===\s*\S|---\s*\S|def\s+\w+|class\s+\w+)
   ```
   This captures Markdown headings (`#`–`######`), CLI/test-runner banners (`=== FAILURES ===`, `--- PASS`), and Python function/class definitions.

### Flush rules

Maintain `cur_heading`, line buffer `buf`, and accumulated character length `buf_len`:

1. **Heading boundary flush:** If the current line is a heading and `buf_len > 200`, flush the current buffer as a chunk before starting the new section. The `> 200` guard prevents tiny front-matter preambles or consecutive stacked headings from fragmenting into degenerate one-line chunks.
2. **Heading update:** If the current line is a heading, set `cur_heading = trim(line)[:120]` (measured in Unicode codepoints / runes).
3. **Size-cap flush:** If `buf_len + rune_len(line) + 1 > max_chars` (default `1,200`) and `buf` is non-empty, flush before appending the line. Every subsequent chunk within the same section inherits `cur_heading` so BM25 heading matches remain attached to deep section bodies.
4. **Empty input invariant:** If no chunks were emitted (empty string), emit a single chunk `("", text)` so `chunk_count >= 1` always holds and `chunk=0` is always valid.

### Deterministic preview format

When `rune_count(text) > threshold`, `index()` returns a bounded preview (~1.5 KB):

```text
[Indexed <tool_name> output: <total_chars> chars, <total_lines> lines, <chunk_count> chunks -> ref_id=<ref_id>]
Headings: <up to 6 unique non-empty headings joined by " | ">
--- head ---
<first 700 runes, right-trimmed>
--- tail ---
<last 500 runes, left-trimmed (omitted if total_chars <= 1200)>
[Query indexed output with ctx_search(ref_id="<ref_id>", query="...") or chunk=0..<chunk_count-1>]
```

Because `head` captures startup banners/headers, `tail` captures final exit summaries/totals, and `Headings` exposes the document skeleton, an agent frequently knows on the very first turn whether the run succeeded or exactly which section keyword to query next.

---

## 4. FTS5 Query Sanitization, BM25 Ranking & Fallback

Raw developer queries routinely contain characters that are syntax errors or column specifiers in SQLite FTS5 (`/` in file paths, `:` in `host:port` or `ERROR:`, `-` interpreted as unary NOT in `foo-bar`, `.` in `v1.2.3`, or uppercase SQL/log words like `NOT NULL`).

### Query sanitization pipeline

1. Extract tokens matching `[A-Za-z0-9_./:-]+`. Non-matching punctuation (`*`, `"`, `(`, `)`, `?`, `!`, `^`) is discarded before reaching FTS5.
2. Cap at **12 tokens** to keep FTS5 query planning bounded.
3. Wrap a token in double quotes (`"<tok>"`) if either:
   - It contains any of `.`, `:`, `-`, or `/` (preventing column-prefix parsing, unary negation, or phrase errors), **or**
   - It is an uppercase FTS5 boolean operator keyword (`AND`, `OR`, `NOT`, `NEAR`), so searching for log text such as `NOT NULL constraint` runs full FTS5 + BM25 instead of failing syntax parsing.
4. Join tokens with spaces (implicit FTS5 `AND` semantics across extracted terms).

### Ranking & fallback paths

- **Empty sanitized query:** Returns the first `limit` chunks of `ref_id` in chunk order.
- **Non-empty sanitized query:** Executes:
  ```sql
  SELECT chunk_idx, heading, body
  FROM chunks_fts
  WHERE ref_id = ? AND chunks_fts MATCH ?
  ORDER BY bm25(chunks_fts, 5.0, 1.0)
  LIMIT ?
  ```
  The column weights `(5.0, 1.0)` apply to the two indexed columns (`heading`, `body`), giving section heading matches **5x** ranking weight over body-only matches.
- **OperationalError fallback:** If SQLite still rejects a `MATCH` expression for any reason, the query falls back transparently to parameterized `WHERE ref_id = ? AND (body LIKE ? OR heading LIKE ?) LIMIT ?` so searches never crash an agent turn on unexpected query syntax.

---

## 5. Process Execution, Isolation & Resource Bounds

### Process-group timeout isolation (`ctx_run`)

Running shell commands through `/bin/sh -c` introduces a classic subprocess leak: killing only the shell PID on timeout leaves background grandchildren (`sleep 30 &`, test servers, pipeline workers) alive and still holding inherited stdout/stderr pipe file descriptors open, causing `cmd.Run()` / `communicate()` to hang indefinitely.

Both implementations prevent this by isolating each command in a fresh process group:

- **Go:** Sets `cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}`, overrides `cmd.Cancel` to send `syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)` to the entire process group, and sets `cmd.WaitDelay = 2 * time.Second` as a hard upper bound on pipe drain after kill.
- **Python:** Launches `subprocess.Popen(..., start_new_session=True)` and calls `os.killpg(proc.pid, signal.SIGKILL)` on `subprocess.TimeoutExpired`.

### Deterministic resource clamps & transport safety

| Parameter / Invariant | Enforcement |
|---|---|
| `ctx_run.timeout` | Clamped to `[1, 300]` seconds (default `60`). |
| `threshold` (`ctx_run`, `ctx_index_file`) | Clamped to `>= 500` characters (default `4000`). |
| `ctx_search.limit` | Clamped to `[1, 10]` chunks (default `5`). |
| Non-UTF-8 file bytes | Replaced with `U+FFFD` (`strings.ToValidUTF8` / `errors="replace"`), preventing JSON serialization errors on binary/mixed logs. |
| Concurrent stdio MCP requests | `internal/mcp` dispatches each JSON-RPC line in its own goroutine with panic recovery and a mutex-guarded response writer, so a slow `ctx_run` never blocks `ping` or concurrent `ctx_search` calls. |
| Per-connection SQLite safety | `internal/sqlite` serializes all CGo calls on a handle with a mutex and copies all bound strings/blobs via `SQLITE_TRANSIENT`. |

---

## 6. Failure Boundaries & Security Scope

1. **`ctx_run` is an output manager, not a sandbox.** Commands execute via `/bin/sh -c` with the full privileges and filesystem access of the user running `ctx-fts-mcp`. Access control, directory scoping, and command approval remain the responsibility of the host agent runtime or OS sandbox.
2. **Untrusted indexed content remains untrusted.** FTS5 search retrieves verbatim slices of logs, files, or web outputs; if indexed text originates from untrusted external sources, pass it through an ingress sanitizer (see [`../ingress-sanitize/`](../ingress-sanitize/)) before indexing or before presenting retrieved chunks to an LLM.
3. **Local cache growth.** Indexed outputs persist in `~/.cache/ctx_fts/store.db` across sessions so long-running workflows can re-query prior `ref_id` values. Because the store is a single disposable cache file, deleting `store.db` (plus `-wal`/`-shm` sidecars) resets storage cleanly with no loss of application state.
4. **POSIX process-group assumption.** Process-group termination (`Setpgid` / `kill(-pid, SIGKILL)`) targets Unix-like systems (macOS, Linux, BSD). Porting to Windows requires replacing `Setpgid` with Win32 Job Objects (`AssignProcessToJobObject` / `TerminateJobObject`).
