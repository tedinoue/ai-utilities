# Book Bible MCP Server

A local, single-file [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server backed by SQLite and FTS5 for maintaining canonical continuity across novels, series, screenplays, and worldbuilding projects.

Instead of stuffing sprawling markdown notes into a context window or relying on fuzzy vector search, `book-bible-server` stores characters, locations, technologies, world rules, plot threads, and timeline events as structured entities with typed attributes, relationship graphs, chapter-level provenance, verification states, and an append-only change audit log.

See [WHITEPAPER.md](WHITEPAPER.md) for the data model, indexing architecture, provenance design, and deterministic continuity verification specification.

## Requirements

- Python 3.10+
- `mcp>=1.0.0` (the official Python MCP SDK, which includes `FastMCP`)
- Everything else uses the Python standard library (`sqlite3` with FTS5, `argparse`, `json`, `datetime`).

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Or install directly from `requirements.txt` without packaging:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the database initializes cleanly:

```bash
python book_bible_server.py --db ./my_novel.db --init-only
```

## Configuration

| Method | Precedence | Purpose | Default |
|---|---|---|---|
| `--db PATH` | 1 (highest) | SQLite database file path | `~/.local/share/book-bible/bible.db` |
| `BOOK_BIBLE_DB` | 2 | Environment variable for DB path (`BOOK_BIBLE_DB_PATH` also accepted) | `~/.local/share/book-bible/bible.db` |
| `--project ID` | 1 (highest) | Default project ID when a tool call omits `project` | `"default"` |
| `BOOK_BIBLE_DEFAULT_PROJECT` | 2 | Environment variable for default project ID | `"default"` |

Parent directories for the SQLite file are created automatically. New projects are created on demand whenever `bible_add_entry` names an unseen project ID, or explicitly via `bible_create_project`.

## MCP Client Setup

### Claude Desktop / Claude Code / MCP-compatible clients

Add the server to your MCP JSON configuration (`claude_desktop_config.json`, `.mcp.json`, or `~/.claude.json`):

```json
{
  "mcpServers": {
    "book-bible": {
      "command": "/path/to/book-bible-server/.venv/bin/python",
      "args": [
        "/path/to/book-bible-server/book_bible_server.py",
        "--db",
        "/path/to/your/book_bible.db",
        "--project",
        "meridian"
      ]
    }
  }
}
```

Alternatively, configure via environment variables using the installed console entrypoint:

```json
{
  "mcpServers": {
    "book-bible": {
      "command": "/path/to/book-bible-server/.venv/bin/book-bible-server",
      "env": {
        "BOOK_BIBLE_DB": "/path/to/your/book_bible.db",
        "BOOK_BIBLE_DEFAULT_PROJECT": "meridian"
      }
    }
  }
}
```

## Tool Reference (17 Tools)

### Project Management

| Tool | Parameters | Description |
|---|---|---|
| `bible_create_project` | `project_id`, `title?`, `description?` | Create a project or update its title and description. Optional — `bible_add_entry` also auto-registers new project IDs. |

### Query Tools

| Tool | Parameters | Description |
|---|---|---|
| `bible_lookup` | `name`, `project?`, `depth="quick"`, `include_deprecated=False` | Resolve an entry by exact, case-insensitive, or substring name match. `"quick"` returns summary, attributes, tags, and compact relationships; `"full"` adds relationship descriptions and chapter references. |
| `bible_search` | `query`, `project?`, `category?`, `status?`, `tags?`, `limit=20` | BM25-ranked SQLite FTS5 search across `name`, `summary`, and `detail` with optional project, category, status, and comma-separated tag filters. |
| `bible_chapter` | `chapter_number`, `project?` | Return every entry and linked attribute established in a specific chapter, grouped by entity. |
| `bible_threads` | `status="open"`, `project?` | List `plot_thread` entries (`"open"` = confirmed/unverified, `"resolved"` = deprecated, `"all"` = every status) with tags and source chapters. |
| `bible_timeline` | `start_date?`, `end_date?`, `project?`, `chapter_start?`, `chapter_end?` | Query `timeline_event` entries sorted chronologically by their `date` attribute, then earliest chapter reference, then creation time. |
| `bible_relationships` | `name`, `relationship_type?`, `depth=1`, `project?` | Traverse the undirected relationship graph from an entry (`depth=1` direct edges; `depth=2` includes two-hop connections annotated with `via`). |

### Write Tools

| Tool | Parameters | Description |
|---|---|---|
| `bible_add_entry` | `project`, `category`, `name`, `summary?`, `detail?`, `status="confirmed"`, `tags?` | Create a new canonical entry. Rejects duplicate names within the same project and logs the creation. |
| `bible_update_entry` | `name`, `project?`, `summary?`, `detail?`, `status?`, `new_name?` | Update summary, detail, status, or rename an entry; automatically syncs FTS5 and records field-level old/new values in `change_log`. |
| `bible_add_attribute` | `name`, `key`, `value`, `project?`, `status="confirmed"`, `chapter_number?`, `chapter_context?` | Attach a typed key-value fact (e.g., `age`, `eye_color`, `date`, `clearance_level`) to an entry and optionally auto-create a linked chapter reference. |
| `bible_update_attribute` | `name`, `key`, `value?`, `status?`, `project?` | Update an attribute's value or verification status and log the transition. |
| `bible_add_relationship` | `name_a`, `name_b`, `relationship_type`, `description?`, `project?` | Connect two entries with a typed edge (e.g., `colleague_of`, `located_in`, `triggers`, `resolves`). |
| `bible_add_chapter_ref` | `entry_name`, `chapter_number`, `context`, `project?`, `attribute_key?`, `chapter_title?`, `page_or_section?` | Cite the chapter and scene where an entry or specific attribute was established. |
| `bible_add_tag` | `entry_name`, `tag`, `project?` | Attach a tag to an entry (idempotent on duplicates). |

### Utility & Verification Tools

| Tool | Parameters | Description |
|---|---|---|
| `bible_stats` | `project?` | Return per-project entry counts by category and verification status, plus attribute, relationship, and chapter reference totals. |
| `bible_verify` | `entry_name`, `status`, `attribute_key?`, `project?` | Transition an entry or attribute between `confirmed`, `unverified`, `deprecated`, and `retconned` with audit logging. |
| `bible_history` | `days=7`, `project?`, `entry_name?` | Inspect recently modified entries and the append-only `change_log` (old/new values per field). |

### Verification Statuses

Every entry and attribute carries one of four statuses:

- `confirmed` — Established in the current manuscript draft.
- `unverified` — Proposed, inferred, or awaiting a check against the manuscript.
- `deprecated` — Superseded or resolved (e.g., closed plot threads or retired locations).
- `retconned` — Intentionally revised; preserved in history so older chapters can be audited for stale details.

## Example Workflow for Novelists & Worldbuilders

1. **Register a project and seed core entities:**
   - Call `bible_create_project(project_id="meridian", title="Station Meridian", description="Near-future orbital mystery")`
   - Call `bible_add_entry(project="meridian", category="character", name="Dr. Elena Vance", summary="Lead astrophysicist aboard Meridian Station.", tags="pov, act_1")`
   - Call `bible_add_attribute(name="Dr. Elena Vance", key="age", value="38", project="meridian", chapter_number=1, chapter_context="Medical intake log lists age 38")`
2. **Track relationships, plot threads, and timeline:**
   - Link characters and places with `bible_add_relationship("Dr. Elena Vance", "Meridian Station", "assigned_to", project="meridian")`.
   - Record open mysteries as `category="plot_thread"` and dated events as `category="timeline_event"` with a `date` attribute (e.g., `"2148-03-14"`).
3. **Pre-draft chapter check:**
   - Before writing Chapter 12, query `bible_chapter(11, project="meridian")`, `bible_threads(status="open", project="meridian")`, and `bible_relationships("Dr. Elena Vance", depth=2, project="meridian")` to pull exact facts without scanning the entire manuscript.
4. **Retcon & editorial audit:**
   - When changing a character's age or timeline date in revision, call `bible_update_attribute` or `bible_verify(..., status="retconned")`, then inspect `bible_lookup(..., depth="full")` to see every chapter reference that must be updated, and review `bible_history(days=30, project="meridian")` to audit every revision made during the pass.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

Or with `pytest` (if installed via `pip install -e ".[dev]"`):

```bash
pytest -v
```

## License

MIT — see [../LICENSE](../LICENSE).
