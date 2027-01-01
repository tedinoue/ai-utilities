# `ctx-fts-mcp`

Zero-dependency Go MCP server (plus an identical pure-stdlib Python library and CLI) implementing the **Context Mode** pattern: bulky command and file outputs are chunked and indexed into a local SQLite FTS5 database (BM25 + Porter stemming), returning a compact ~1.5 KB preview and `ref_id` to the LLM instead of flooding the context window.

See [WHITEPAPER.md](WHITEPAPER.md) for the complete architecture, storage schema, heading-aware chunking algorithm, FTS5 query sanitization rules, process-group timeout isolation, and resource bounds.

## Prerequisites

- **Go 1.22+** with CGo enabled and system **`libsqlite3`** (compiled with FTS5):
  - **macOS:** Included with Xcode Command Line Tools (`xcode-select --install`). No extra packages needed.
  - **Debian / Ubuntu:** `sudo apt-get install build-essential libsqlite3-dev`
  - **Fedora / RHEL:** `sudo dnf install gcc sqlite-devel`
- **Python 3.10+** (optional, for the pure-stdlib Python library/CLI; uses only the standard library's `sqlite3` module).

## Build, test & install

```bash
make test              # runs `go test -race -v ./...` and Python unittest suite
make build             # builds ./bin/ctx-fts-mcp
make install           # installs to ~/.local/bin/ctx-fts-mcp (override with BINDIR=...)
```

Or run Go and Python directly:

```bash
cd go && go test -race -v ./... && go build -trimpath -ldflags="-s -w" -o ../bin/ctx-fts-mcp ./cmd/ctx-fts-mcp
python3 -m unittest discover -s python -v
```

## MCP client configuration

Register the compiled binary as a stdio MCP server in your client's JSON config:

```json
{
  "mcpServers": {
    "ctx-fts": {
      "command": "/usr/local/bin/ctx-fts-mcp",
      "args": ["--cwd", "/path/to/your/workspace"],
      "env": {
        "CTX_FTS_DB": "~/.cache/ctx_fts/store.db"
      }
    }
  }
}
```

### CLI flags & environment variables

Flags take precedence over environment variables, which take precedence over defaults.

| Flag | Environment variable | Default | Purpose |
|---|---|---|---|
| `--db <path>` | `CTX_FTS_DB` | `~/.cache/ctx_fts/store.db` | SQLite FTS5 database file (parent directory created automatically) |
| `--cwd <path>` | `CTX_FTS_CWD` | Current working directory (`os.Getwd()`) | Default working directory for `ctx_run` when `cwd` argument is omitted |

## MCP tool reference

### `ctx_run`

Execute a local shell command via `/bin/sh -c` in an isolated process group. If combined `[exit N]\n<stdout>[--- stderr ---\n<stderr>]` output is `<= threshold` characters, it returns verbatim; otherwise it indexes the full output and returns a compact preview + `ref_id`.

| Argument | Type | Default | Constraints |
|---|---|---|---|
| `command` | `string` (required) | — | Shell command string |
| `cwd` | `string` | Server default CWD | Working directory (`~` expanded) |
| `timeout` | `integer` | `60` | Clamped to `[1, 300]` seconds; kills full process group on expiry |
| `threshold` | `integer` | `4000` | Clamped to `>= 500` characters |

### `ctx_index_file`

Read a local file (replacing invalid UTF-8 bytes with `U+FFFD`). Files `<= threshold` characters return verbatim; larger files are indexed and return a compact preview + `ref_id`.

| Argument | Type | Default | Constraints |
|---|---|---|---|
| `path` | `string` (required) | — | File path (`~` expanded); must be a regular file |
| `threshold` | `integer` | `4000` | Clamped to `>= 500` characters |

### `ctx_search`

Query an indexed output by `ref_id` using SQLite FTS5 BM25 + Porter stemming (with heading weight `5.0` vs body weight `1.0`), or fetch an exact 0-based `chunk` verbatim.

| Argument | Type | Default | Constraints |
|---|---|---|---|
| `ref_id` | `string` (required) | — | 8-character hex ID from an indexed preview |
| `query` | `string` | `""` | Search terms (if empty, returns the first `limit` chunks) |
| `chunk` | `integer \| null` | `null` | When set, returns that exact 0-based chunk |
| `limit` | `integer` | `5` | Clamped to `[1, 10]` |

Example response:

```json
{
  "ok": true,
  "ref_id": "a1b2c3d4",
  "query": "connections refused 5432",
  "chunk_count": 18,
  "matches": [
    {
      "chunk": 9,
      "heading": "## Failure Section",
      "body": "## Failure Section\nERROR: database connection refused on port 5432 during migration"
    }
  ]
}
```

## Python library, CLI & optional MCP wiring

`python/tool_fts.py` has **zero third-party dependencies** and uses the exact same SQLite schema as the Go server, so databases are interoperable between both runtimes.

### Standalone CLI

```bash
python3 python/tool_fts.py run "pytest -vv" --threshold 4000
python3 python/tool_fts.py index --file ./build.log --threshold 4000
python3 python/tool_fts.py search a1b2c3d4 --query "connection refused" --limit 5
python3 python/tool_fts.py search a1b2c3d4 --chunk 0
```

### Python library (custom agent loops)

```python
from tool_fts import ToolOutputStore, maybe_offload, SCHEMA, tool

preview, ref_id = maybe_offload(huge_stdout, tool_name="shell", db_path="~/.cache/ctx_fts/store.db")
if ref_id:
    result_json = tool({"ref_id": ref_id, "query": "timeout error"}, db_path="~/.cache/ctx_fts/store.db")
```

`SCHEMA` provides an OpenAI/Anthropic-compatible function-calling tool definition (`SearchOutput`) ready to pass into any tool-calling loop.

### Optional Python FastMCP wrapper

If you prefer a Python-only MCP server (and have the optional `mcp` package installed), wrap `tool_fts.py` in ~15 lines:

```python
from mcp.server.fastmcp import FastMCP
import tool_fts as tf

mcp = FastMCP("ctx-fts")

@mcp.tool()
def ctx_run(command: str, cwd: str = "", timeout: int = 60, threshold: int = 4000) -> str:
    return tf.run_command(command, cwd=cwd, timeout=timeout, threshold=threshold)

@mcp.tool()
def ctx_search(ref_id: str, query: str = "", chunk: int | None = None, limit: int = 5) -> str:
    return tf.tool({"ref_id": ref_id, "query": query, "chunk": chunk, "limit": limit})

if __name__ == "__main__":
    mcp.run()
```
