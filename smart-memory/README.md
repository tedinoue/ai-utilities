# SMART Memory (`smart-memory`)

**SMART** — **Synthetic Memory Activation and Retrieval Threading** — is a local-first, linked, calibrated episodic and procedural memory server for AI agents, exposed over the Model Context Protocol (MCP).

Everything lives in a single SQLite database (WAL mode + FTS5 + float32 sidecar embeddings). No vector database daemon, no graph database, and no hosted memory service are required.

For the complete design rationale, mathematical formulation, schema invariants, and failure boundaries, see [WHITEPAPER.md](WHITEPAPER.md).

---

## Why SMART

Naive vector RAG breaks down when an agent operates across weeks or months:

- **Flat cosine top-$k$ cannot tell signal from noise** — an unrelated query still returns $k$ confident-looking rows.
- **Multiplicative age/importance decay collapses dynamic range** — whichever scalar spans a wider range dominates similarity and buries the right answer.
- **In-place memory edits erase history** — rewriting a memory turns learning into silent drift.
- **Episodic and procedural knowledge age oppositely** — an episode ages gently, while an unverified how-to or stale constraint becomes hazardous.
- **Silent MCP argument dropping corrupts calls** — standard FastMCP defaults to Pydantic `extra="ignore"`, silently discarding misspelled filter parameters.

SMART addresses each of these structurally:

1. **Per-scope nonsense-probe calibrated `recall()`** — ranks by raw cosine similarity (no multiplicative decay) and classifies every hit against out-of-domain probes in the caller's exact scope into explicit confidence bands (`strong`, `moderate`, `weak`, `none`) with full `searched` provenance.
2. **Shannon surprise-weighted MMR (`memory_surprise_search`)** — vectorized $O(k \cdot n)$ Maximal Marginal Relevance with chunk-level best-vector scoring for long rows, a 2-slot whole-row head guarantee, `exclude_ids` deduplication against `memory_recent`, and strict `min(k, budget_rows)` budget caps.
3. **Directed weighted associative graph (`memory_link`, `memory_links`, `memory_graph`)** — one-way edges `(from_id, to_id, owner, strength, flags, why)` with strength-tiered 1-hop spreading activation and a save-time candidate queue (`memory_link_queue` / `memory_link_queue_settle`) so agents decide their own associations.
4. **Non-destructive supersession & retirement (`memory_supersede`, `memory_retire`, `memory_rewrite`)** — corrections are new memories linked by explicit reason; superseded rows drop out of default search while their current truth stands in their place (`stands_for_superseded`).
5. **Procedural memory bag (`proc_save`, `proc_ask`, `proc_verify`)** — separate table with 3-field freshness (`verified_on`, `depends_on`, `last_known_negative`), `retired_constraint` as a first-class type, and loud misses when nothing covers a query.
6. **Index-time & serve-time credential and `<5` alphanumeric guards** — secrets and contentless stubs never leak into associative search while remaining accessible via explicit ID or tag queries.
7. **Generic 3-tier courtesy visibility** — `namespace` + `author` + `visibility` (`public`, `namespace`, `private`). Default reads see `public` + caller's `namespace` + caller's own `private` rows; `include_private=True` or direct ID lookup opens any row transparently.
8. **Strict FastMCP `_CheckedArgs` boundary** — rejects unknown or misspelled MCP arguments (`extra="forbid"`) with a single self-healing error listing every valid parameter.

---

## Quick Start

### Installation

Core server (pure Python + `mcp`; works offline with `HashEmbedder`):

```bash
pip install -e .
```

With local neural embeddings (`BAAI/bge-small-en-v1.5` via `fastembed` + `numpy`, no GPU or API key required):

```bash
pip install -e ".[embeddings]"
```

### Running the MCP Server

```bash
# Default DB: ~/.local/share/smart-memory/smart_memory.db
smart-memory-server

# Custom database path and embedding backend
smart-memory-server --db /path/to/smart_memory.db --embedder fastembed

# Deterministic offline mode (zero downloads)
SMART_MEMORY_EMBEDDER=hash smart-memory-server --db /tmp/dev_memory.db
```

### MCP Client Configuration

Add `smart-memory` to your MCP client configuration (Claude Desktop, Claude Code, Cursor, or any stdio MCP host):

```json
{
  "mcpServers": {
    "smart-memory": {
      "command": "smart-memory-server",
      "args": ["--db", "/path/to/smart_memory.db"],
      "env": {
        "SMART_MEMORY_EMBEDDER": "fastembed"
      }
    }
  }
}
```

Or invoke directly through a virtual environment without global install:

```json
{
  "mcpServers": {
    "smart-memory": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "smart_memory.server", "--db", "/path/to/smart_memory.db"],
      "env": {
        "SMART_MEMORY_EMBEDDER": "fastembed"
      }
    }
  }
}
```

---

## Embedding Backends

`SMART_MEMORY_EMBEDDER` selects the pluggable `Embedder` implementation:

| Value | Backend | Dimensions | Dependencies | Use Case |
|---|---|---|---|---|
| `fastembed` | `FastEmbedder` (`BAAI/bge-small-en-v1.5`) | 384 | `fastembed`, `numpy` | Production local ONNX semantic embeddings |
| `hash` | `HashEmbedder` (BLAKE2b signed feature hashing) | 384 | Python stdlib only | Offline CI, unit tests, deterministic smoke runs |
| `auto` (default) | Selects `fastembed` if installed, else raises a clear setup hint | 384 | — | Safe default without silent degradation |

Vector math automatically uses `numpy` when installed and falls back transparently to pure-Python `array('f')` / `math` over the exact same IEEE-754 little-endian `float32` SQLite BLOB format.

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `SMART_MEMORY_DB` | `~/.local/share/smart-memory/smart_memory.db` | SQLite database path (overridden by `--db`) |
| `SMART_MEMORY_EMBEDDER` | `auto` | Embedding backend: `auto`, `fastembed`, or `hash` |
| `SMART_MEMORY_UNKNOWN_ARGS` | `refuse` | Strict MCP argument handling: `refuse` (`extra="forbid"`), `warn`, or `ignore` |
| `SMART_MEMORY_PROC_MIN_SIM` | Backend default (`0.62` fastembed / `0.28` hash) | Cosine similarity floor for `proc_ask` hits |
| `SMART_MEMORY_PROC_NEAR_SIM` | Backend default (`0.45` fastembed / `0.14` hash) | Floor for demoted title-only `nearest_neighbours` on a loud miss |
| `SMART_MEMORY_PROC_STALE_DAYS` | `45` | Days before unverified procedures or untouched constraints are flagged `STALE` |

---

## MCP Tool Reference

### Episodic & Semantic Memory

| Tool | Purpose |
|---|---|
| `memory_save` | Save a memory (`title`, `content`, `author`, `namespace`, `visibility`, `mem_type`, `importance`, `session_date`, `unresolved`, `breadcrumb`), embed + chunk if indexable, return nearest `check_these` neighbors, and enqueue link candidates. |
| `memory_query` | Query by direct `ids` (opens any row transparently with full supersession chains and optional `history`), safe FTS5 `search` (with automatic partial-match fallback), or structured filters (`namespace`, `author`, `tags`, `mem_type`, `min_importance`). |
| `memory_recent` | Return the `n` most recent visible memories (pair with `memory_surprise_search(..., exclude_ids=...)` at session start). |
| `memory_surprise_search` | Surprise-weighted MMR search (`lambda_=0.8`, chunk best-vector tail, 2-slot whole-row head, budget cap, supersession stand-in, 1-hop linked neighbors). |
| `memory_supersede` | Non-destructively mark `stale_id` superseded by `superseded_by` with a required `reason` (supports `machine=True` evidence-gated proposals). |
| `memory_unsupersede` | Clear a supersession mark or pending proposal and log the unmark. |
| `memory_retire` / `memory_unretire` | Archive/de-index a memory without deleting its row, links, vectors, or history, and restore it byte-for-byte. |
| `memory_rewrite` / `memory_restore` | Revise a memory in place while archiving the prior version in `memory_history`; restore any archived version or cleared `unresolved` flag. |
| `memory_resolve` | Clear an `unresolved` obligation flag and archive the cleared line. |
| `memory_set_visibility` | Change courtesy visibility (`public` / `namespace` / `private`) with history logging. |
| `memory_fold` / `memory_unfold` | Fold a confirmed duplicate into an older held row (hiding it from similarity search) or unfold with a permanent override. |
| `memory_delete` | Permanently delete a row, recording only metadata and content SHA-256 in `memory_deletions`. |

### Associative Graph & Link Queue

| Tool | Purpose |
|---|---|
| `memory_link` | Create or update a directed weighted edge `from_id -> to_id` with `strength` (`0..5`), `scope` (`public` / `namespace` / `private`), `persists`, and one-line `why`. |
| `memory_unlink` | Remove a directed edge under the caller's resolved owner scope. |
| `memory_links` | Inspect incoming and outgoing directed links for a memory (plus hidden-owner count). |
| `memory_graph` | Export compact edge tuples `[from_id, to_id, strength, owner, persists, automatic, why]`. |
| `memory_link_queue` | View candidate associative pairs queued automatically at save time. |
| `memory_link_queue_settle` | Batch-settle queued pairs into directional links (`a_to_b`, `b_to_a`, `why`) or dismiss them. |

### Calibrated Recall & Procedural Memory

| Tool | Purpose |
|---|---|
| `recall` | Multi-corpus (`memories`, `procedures`) raw-similarity recall calibrated against per-scope nonsense probes (`strong` / `moderate` / `weak` / `none` bands) with full `searched` provenance. |
| `proc_save` | Save a `procedure`, `constraint`, or `retired_constraint` with 3-field freshness (`verified_on`, `depends_on`, `last_known_negative`) and shape advisory. |
| `proc_update` | Edit procedure wording, dependencies, or type without altering `verified_on`. |
| `proc_verify` | Stamp empirical verification (`ok=True` -> `verified_on`; `ok=False` -> `last_known_negative`). |
| `proc_ask` | Query procedures with read-time freshness notes, `USE WHEN` extraction, and explicit loud misses below `min_sim`. |
| `proc_list` | Browse procedures newest-first with read-time freshness notes. |

---

## Running Tests

The unit test suite runs completely offline using temporary SQLite databases and `HashEmbedder`:

```bash
python3 -m unittest -v tests/test_smart_memory.py
```

---

## License

MIT — see [../LICENSE](../LICENSE).
