# Structured Continuity Architecture for Long-Form Fiction & Worldbuilding

## 1. Why Fiction Continuity Fails in Flat Markdown and Vector RAG

Maintaining canon across a novel, trilogy, or multi-author series is a structured data problem disguised as a prose problem. As a manuscript grows past 40,000 words, two common tooling approaches break down in predictable ways:

1. **Flat Markdown "bible" files exceed working attention and drift silently.**
   - Loading a 50-page character/world file into an LLM context window consumes tokens on unrelated entities, dilutes attention across competing details, and forces linear scanning to answer relational questions ("which chapters mention the station's oxygen reserve?").
   - Prose bullets conflate *draft ideas*, *confirmed canon*, and *retconned facts* in the same paragraph. When an author revises a character's age in Chapter 14, there is no structured index pointing back to Chapters 2 and 7 where the old age was stated.
2. **Vector RAG retrieves semantically similar prose, not canonical truth.**
   - Embedding search excels at thematic similarity, not exact factual lookup. Asking for a character's clearance level or whether a plot thread was resolved returns top-$k$ chunks ranked by cosine similarity—often pulling an outdated draft paragraph or an adjacent character's scene while omitting a terse canonical attribute.
   - Vector stores lack native foreign keys, multi-hop graph traversal, chronological range queries, and deterministic status filtering (`confirmed` vs. `unverified` vs. `retconned`).

`book-bible-server` solves this by modeling continuity as a lightweight relational + full-text database exposed over the Model Context Protocol (MCP), keeping canonical queries deterministic, fast, and inspectable with standard SQLite tooling.

---

## 2. Core Design Principles

1. **Entity-Attribute-Relationship separation.** Prose summaries live on the entity; atomic checkable facts (age, dates, physical markers, rules) live in `attributes`; links between entities live in `relationships`.
2. **Chapter-indexed provenance.** Facts do not float free of the manuscript. `chapter_refs` binds either an entire entry or a specific attribute to a `(chapter_number, chapter_title, page_or_section, context)` citation.
3. **Explicit epistemic status.** Every entry and attribute carries a validated lifecycle status (`confirmed`, `unverified`, `deprecated`, `retconned`) so unverified working notes and intentional retcons never masquerade as established canon.
4. **Append-only change provenance.** Every create, field update, attribute mutation, relationship addition, and status transition writes a timestamped record to `change_log` with `old_value` and `new_value`.
5. **Local-first, zero-service footprint.** A single SQLite file in WAL mode with built-in FTS5 requires no external database daemon, no embedding pipeline, and no network round trips.

---

## 3. Multi-Project Data Model

All tables are scoped by `project_id` (foreign-keyed to `projects.id`), allowing one SQLite database to hold multiple standalone novels, books in a series, or companion worldbuilding guides without cross-talk.

```
projects (id, title, description, created_at, updated_at)
  │
  ├── entries (id, project_id, category, name, summary, detail, status, created_at, updated_at)
  │     ├── entries_fts [FTS5 external-content virtual table synced via triggers]
  │     ├── attributes (id, entry_id, key, value, status, created_at, updated_at)
  │     ├── tags (id, entry_id, tag)  [UNIQUE(entry_id, tag)]
  │     ├── relationships (id, entry_id_a, entry_id_b, relationship_type, description, created_at)
  │     └── chapter_refs (id, entry_id, attribute_id?, project_id, chapter_number, chapter_title, context, page_or_section, created_at)
  │
  └── change_log (id, project_id, entry_id?, entry_name, action, target_type, field, old_value, new_value, created_at)
```

### Key Schema Invariants

- **Referential integrity:** `PRAGMA foreign_keys = ON` is enabled on every connection. Cascading deletes on `attributes`, `relationships`, `chapter_refs`, and `tags` prevent orphan rows; `change_log.entry_id` uses `ON DELETE SET NULL` alongside a denormalized `entry_name` so audit history survives entry deletion.
- **External-content FTS5 synchronization:** `entries_fts` mirrors `(name, summary, detail)` without duplicating storage on disk and is maintained atomically by SQLite `AFTER INSERT`, `AFTER UPDATE`, and `AFTER DELETE` triggers. Renaming or revising an entry immediately updates search results inside the same transaction.
- **Auto-project registration:** Referencing a new `project` in `bible_add_entry` automatically inserts a row in `projects`, while `bible_create_project` lets authors set explicit titles and descriptions at any time.
- **UTC ISO-8601 timestamps:** All `created_at` and `updated_at` fields use `YYYY-MM-DDTHH:MM:SZ`, guaranteeing lexicographical ordering across time zones and machines.

---

## 4. Query & Retrieval Architecture

### Name Resolution (`_resolve_entry`)

Human authors and LLM agents refer to entities inconsistently ("Vance", "dr. elena vance", "Dr. Elena Vance"). Lookup uses a deterministic three-tier cascade scoped to the active project:

1. Exact match (`name = ?`)
2. Case-insensitive exact match (`LOWER(name) = LOWER(?)`)
3. Substring match (`name LIKE ?`) ordered by `LENGTH(name) ASC, id ASC` so shorter canonical names beat derivative entries

By default, lookup skips `deprecated` entries so retired drafts do not shadow active canon; write and verification tools (`bible_update_entry`, `bible_update_attribute`, `bible_verify`) enable `include_deprecated=True` so any entry can be restored or re-verified.

### Progressive Disclosure (`depth="quick"` vs. `depth="full"`)

To keep agent context windows lean:

- `depth="quick"` returns the entry, its attributes, tags, and compact `(name, type)` relationship pairs.
- `depth="full"` adds relationship descriptions and the complete ordered list of `chapter_refs`.

### Safe FTS5 Search (`bible_search`)

User queries are tokenized on whitespace, each token is quoted with internal quotes escaped (`"` → `""`), and tokens are joined with `OR`. This gives two properties simultaneously:

1. **Zero FTS5 syntax errors** on punctuation-heavy fiction names (hyphenated locations, apostrophes, colons, or empty strings).
2. **High recall with BM25 ranking:** Multi-term queries match entries containing any term while SQLite's built-in `ORDER BY rank` surfaces entries matching more terms first.

Structured filters (`project`, `category`, `status`, `tags`) apply deterministically alongside full-text scoring.

### Relationship Graph Traversal (`bible_relationships`)

Relationships are stored as typed edges `(entry_id_a, entry_id_b, relationship_type, description)` and queried bidirectionally so an author never has to remember which side was entered first.

- `depth=1` returns direct neighbors.
- `depth=2` performs a breadth-first expansion with a visited set to prevent cycles, annotating second-hop edges with `via: <bridge_entry_name>`.

### Chronological Timeline & Plot Threads

- **Timeline (`bible_timeline`):** Selects `category = 'timeline_event'`, optionally filters by `chapter_refs` range (`chapter_start`, `chapter_end`) and ISO date bounds (`start_date`, `end_date` on the `date` attribute), and sorts deterministically by `(date_attribute, earliest_chapter_number, created_at, id)`. Entering backstory events late in the draft still places them in true story chronology.
- **Plot threads (`bible_threads`):** Tracks `category = 'plot_thread'` entries across open (`confirmed`, `unverified`), resolved (`deprecated`), and `all` views, paired with every chapter that planted or advanced the thread.

---

## 5. Change-History Provenance & Deterministic Continuity Verification

### Audit Trail (`change_log` + `bible_history`)

Every state-changing tool writes granular mutation rows:

- `create` (entry created with initial category)
- `update` (one row per modified column: `name`, `summary`, `detail`, `status`)
- `add_attribute` / `update_attribute` (key, old value, new value, status changes)
- `add_relationship` (source, relationship type, target)
- `verify` (status transitions on entries or individual attributes)

`bible_history(days, project?, entry_name?)` returns both recently touched entries and the ordered `change_log`, enabling full forensic review of an editorial pass or a single character's evolution.

### Deterministic Continuity Verification Workflow

Because status transitions and chapter citations are first-class relational data, continuity checks become repeatable deterministic queries rather than ad-hoc rereads:

1. **Unverified fact sweep:** `bible_stats` reports exact counts of `unverified` entries per project; `bible_search` or `bible_lookup` inspects them, and `bible_verify` promotes each fact to `confirmed` once checked against the manuscript.
2. **Retcon impact analysis:** Before altering a canonical detail (e.g., changing a ship's launch year or character age), query `bible_lookup(name, depth="full")` to enumerate every `chapter_refs` row citing that entity or attribute, update the fact via `bible_update_attribute` or mark the old entry `retconned`, and systematically patch each listed chapter.
3. **Chapter pre-flight:** Query `bible_chapter(n)` for every fact established in chapter `n` alongside `bible_threads(status="open")` so dangling setups and chapter-local constraints remain explicit during drafting and line editing.

---

## 6. MCP Tool Contract & Portability

The server exposes 17 JSON-returning tools over `FastMCP` (stdio transport), requiring only `mcp>=1.0.0` beyond the Python standard library. Because the entire state lives in a standard SQLite 3 database with explicit foreign keys and FTS5 triggers:

- Any external script, editor plugin, or SQLite browser can inspect, back up, diff, or export the bible directly without going through the MCP process.
- Multiple concurrent readers are supported safely via WAL mode (`PRAGMA journal_mode=WAL`).
- The schema and tool semantics translate cleanly to any other MCP SDK language (TypeScript, Go, Rust) against the exact same `.db` file.
