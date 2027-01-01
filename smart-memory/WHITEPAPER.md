# SMART: Synthetic Memory Activation and Retrieval Threading

*An architecture specification for local-first, linked, calibrated episodic and procedural memory in long-lived AI agents.*

---

## 1. Why Naive Vector RAG and Age Decay Fail Long-Lived Agents

Most agent memory implementations treat long-term memory as a single vector table ranked by cosine similarity—often multiplied by recency and importance heuristics. Across weeks or months of real work, five structural failures emerge:

1. **Uncalibrated similarity hides absence.** Cosine top-$k$ always returns $k$ rows. Without measuring what *unrelated* queries score in the exact same corpus and visibility scope, an agent cannot distinguish a genuine match from nearest-neighbor noise. Conversely, a hard global similarity threshold fails in the opposite direction: different embedding spaces and different domain densities sit on incompatible score distributions.
2. **Multiplicative decay collapses dynamic range.** Scoring by $\text{sim}(q, m) \times \text{importance} \times 2^{-\text{age}/\tau}$ allows whichever scalar has the widest ratio in a given pool to override semantic relevance. A high-importance or recent irrelevant row crowds out an older exact answer, and reporting the scaled product as similarity misleads downstream callers.
3. **In-place rewriting turns learning into silent drift.** Overwriting an existing memory when facts change erases provenance, breaks causal chains, and makes it impossible to distinguish legitimate revision from cumulative paraphrase drift.
4. **Episodic and procedural knowledge have opposite aging curves.** An episodic observation remains historically true forever and fades gently from volunteered context; a procedure or operational constraint becomes *more* hazardous as underlying tools, APIs, and hosts drift. Mixing them in one table hides verification age and turns stale walls into permanent false beliefs.
5. **Single-row retrieval misses relational knowledge.** Many operational answers live in the *relationship* between two memories—an outage and the invariant it established, or a decision and its later exception—which no single embedding chunk states completely.

**SMART** (**Synthetic Memory Activation and Retrieval Threading**) resolves these failures inside a single local SQLite database exposed over the Model Context Protocol (MCP), keeping every ranking decision inspectable, deterministic, and independent of external vector or graph services.

---

## 2. Core Design Principles

1. **Authored persistence.** Agents write memories in their own words and decide their own links and supersessions. Automated components may *propose* candidates (nearest neighbors at save, formation link-queue pairs, proposed corrections), never silently mutate settled truth without explicit evidence.
2. **Never rewrite history to correct a fact; supersede it with a reason.** Corrections are new rows linked via `superseded_by` and logged in an append-only audit table. Default searches replace superseded rows with their current truth (`stands_for_superseded`), while direct ID inspection preserves the full chain.
3. **Being shown earns nothing; intentional use does.** Passive retrieval in a search bag never reinforces a memory or link—otherwise frequently retrieved generalities self-amplify until relevance disappears. Only deliberate acts (opening by ID, correcting a row) credit reinforcement.
4. **Courtesy visibility in SQL, never post-filtering.** Three-tier visibility (`public`, `namespace`, `private`) is evaluated inside SQL predicates on every read so pagination and calibration bands reflect the caller's actual pool. Visibility prevents cross-namespace clutter; direct ID lookup or `include_private=True` remains transparent.
5. **Separate episodic memory from procedural freshness.** Procedures, active constraints, and retired constraints live in a dedicated table with three independent freshness signals (`verified_on`, `depends_on`, `last_known_negative`) and loud misses.
6. **Strict boundary hygiene.** Contentless stubs and credentials are suppressed at both index time and serve time by shared predicates, and the MCP tool boundary forbids unknown arguments rather than silently dropping them.

---

## 3. Data Model & Schema Invariants

All state resides in one SQLite 3 database running in WAL mode (`PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=30000`, `PRAGMA foreign_keys=ON`):

```
memories (episodic / semantic / procedural rows, visibility, supersession, retirement, fold)
  ├── memories_fts               [FTS5 external-content virtual table synced via triggers]
  ├── memory_embeddings          [entry_id -> 384-dim float32 BLOB, model_id]
  ├── memory_chunk_embeddings    [(entry_id, chunk_no) -> overlapping window float32 BLOB, src_hash]
  ├── memory_links               [(from_id, to_id, owner) -> strength, flags, why] WITHOUT ROWID
  ├── link_queue                 [(owner, new_id, cand_id) -> reason, created_at]
  ├── memory_supersessions       [append-only mark / propose / unmark audit log]
  ├── memory_history             [append-only rewrite / retire / resolve / visibility audit log]
  ├── dedupe_overrides           [permanent unfold pairs preventing re-fold]
  ├── dedupe_log                 [append-only fold / unfold / propose log]
  └── memory_deletions           [metadata + SHA-256 deletion log, no deleted prose]

procedures (procedure / constraint / retired_constraint + 3-field freshness)
  ├── proc_embeddings            [proc_id -> float32 BLOB, model_id]
  └── proc_dep_checks            [(proc_id, host, dep) -> status, target, counts, checked_at_utc]
```

### Key Invariants

- **Atomic FTS5 synchronization:** `memories_fts` mirrors `(title, content)` via `AFTER INSERT`, `AFTER UPDATE`, and `AFTER DELETE` triggers without duplicating text storage.
- **Cascading referential integrity:** Deleting a memory cascades to `memory_embeddings`, `memory_chunk_embeddings`, `memory_links`, `link_queue`, and `memory_history`, automatically unfolds any rows carrying `duplicate_of = old.id`, and writes a metadata-only row to `memory_deletions`.
- **Portable IEEE-754 float32 BLOBs:** Embeddings are stored as little-endian `float32` byte buffers (`dim * 4` bytes). Both NumPy and pure-Python `array('f')` read and write the identical binary representation.
- **Multi-agent namespace & courtesy visibility:** Every memory carries `(namespace, author, visibility)`. Default read clauses admit:
  $$\text{visible}(m) \iff (m.\text{visibility} = \text{'public'}) \;\lor\; (m.\text{visibility} = \text{'namespace'} \land m.\text{namespace} = \text{caller\_ns}) \;\lor\; (m.\text{visibility} = \text{'private'} \land \text{caller} \in m.\text{authors})$$

---

## 4. Retrieval Architecture

### 4.1 Pluggable Embedding Layer & Windowed Chunking

The `Embedder` protocol abstracts vector generation behind `embed_one(text)` and `embed_batch(texts)`:

- **`FastEmbedder`**: Local ONNX inference (`BAAI/bge-small-en-v1.5`, 384 dims), L2-normalized.
- **`HashEmbedder`**: Deterministic pure-stdlib BLAKE2b signed feature hashing over word unigrams, word bigrams, and character 4-grams into 384 dimensions, enabling offline unit tests and CI without model downloads.

Small transformer encoders silently truncate inputs past ~512 tokens. Any memory whose combined `title + content` exceeds `CHUNK_MIN_CHARS = 2000` is additionally split into overlapping windows (`CHUNK_CHARS = 1500`, `CHUNK_STEP = 1200`, title prefix capped at 200 chars) stored in `memory_chunk_embeddings` alongside a `src_hash`. At query time:

$$\text{sim}_{\text{eff}}(q, m) = \max\Big(\langle q, v_{\text{row}}(m)\rangle,\; \max_{c \in \text{chunks}(m)} \langle q, v_c\rangle\Big)$$

Embedding computation executes *before* opening SQLite write transactions so lock hold times remain minimal under concurrent MCP clients.

### 4.2 Shannon Surprise-Weighted MMR (`memory_surprise_search`)

Boot-time and associative retrieval optimizes marginal information gain over already-selected items via vectorized $O(k \cdot n)$ Maximal Marginal Relevance:

$$\text{MMR}(m) = \lambda \cdot \text{sim}_{\text{eff}}(q, m) - (1 - \lambda) \cdot \max_{j \in S} \langle v_{\text{row}}(m), v_{\text{row}}(j) \rangle, \;\; \lambda = 0.8$$

Three load-bearing constraints govern selection:

1. **2-slot whole-row head guarantee (`MMR_HEAD_SLOTS = 2`):** The first two slots are filled strictly by raw whole-row similarity $\langle q, v_{\text{row}}(m)\rangle$ with zero diversity penalty and without chunk boost. A correction is always semantically adjacent to what it corrects; applying MMR from slot 1 penalizes the correction hardest and buries it behind unrelated tail hits.
2. **Strict budget-cap intersection:** When both `k` and `budget_chars` are supplied, the returned page size is $\min(n,\; \max(\text{MMR\_HEAD\_SLOTS},\; \min(k, \lfloor\text{budget\_chars}/\text{chars\_per\_row}\rfloor)))$. Neither ceiling silently overrides the other, and the head slots are never truncated.
3. **Optional stored decay without corrupting similarity:** When `decay=True`, ranking multiplies by stored `decayed_weight / importance` while rows carrying an `unresolved` obligation bypass decay entirely. Both raw `sim_to_query` and `ranking_score` are returned separately so callers never mistake a decayed rank for semantic similarity.

### 4.3 Raw Similarity & Per-Scope Nonsense-Probe Calibration (`recall`)

Multi-corpus `recall()` searches across eligible corpora (`memories`, `procedures`) using **raw cosine similarity**—zero multiplicative age or importance weights.

To answer *"does the store actually hold anything about this?"* without brittle global thresholds, `recall()` calibrates every query against five out-of-domain nonsense probes (`CALIBRATION_PROBES`) evaluated over the **exact same caller, namespace, visibility, and source scope**, caching $(\mu_{\text{noise}}, M_{\text{noise}})$ per scope with a TTL:

- $\mu_{\text{noise}}$ = mean top-1 cosine similarity across the nonsense probes
- $M_{\text{noise}}$ = maximum top-1 cosine similarity across the nonsense probes
- $\theta_{\text{strong}} = M_{\text{noise}} + \max\big(0.04,\; 0.5 \cdot (M_{\text{noise}} - \mu_{\text{noise}})\big)$ (when $M_{\text{noise}} > 0$)

Each hit is classified into an explicit confidence band:

| Band | Condition ($M_{\text{noise}} > 0$) | Interpretation |
|---|---|---|
| `strong` | $\text{sim} > \theta_{\text{strong}}$ | Clearly above the scope's nonsense distribution |
| `moderate` | $M_{\text{noise}} < \text{sim} \le \theta_{\text{strong}}$ | Above observed probe max, inside transition margin |
| `weak` | $\mu_{\text{noise}} \le \text{sim} \le M_{\text{noise}}$ | Inside the scope's nonsense top-1 band |
| `none` | $\text{sim} < \mu_{\text{noise}}$ | Below average unrelated-query similarity |

When every returned hit falls in `weak` or `none`, the response sets `all_in_noise: true` with an explicit warning.

To prevent a large corpus from crowding out a smaller one, each live corpus receives a per-source seat cap $\lceil k / |\text{live}|\rceil$ (with a floor of `MMR_HEAD_SLOTS + 1` for `memories`), seating each live source's top hit first and reporting exact `rank_inversion` if capping evicted a higher-scoring row. Every response includes a complete `searched` provenance object (`eligible`, `coverage` date windows, `considered`, `returned`, `cutoff_sim`, `screened_credentials`, `screened_empty`, `unindexed`, `noise_band`, `complete`, `errors`).

---

## 5. Directed Associative Graph & 1-Hop Spreading Activation

Associations are modeled as lean, directed, weighted edges:

```sql
memory_links(from_id, to_id, owner, strength, flags, why)
PRIMARY KEY (from_id, to_id, owner) WITHOUT ROWID
```

- **Directionality:** Associative recall is asymmetric (an incident strongly activates its invariant; an invariant weakly activates any single incident). Bidirectional links are two independent rows with independent strengths.
- **Scoped ownership:** Each link is owned by `"public"` (followed by all callers), `"namespace:<ns>"` (followed by members of that namespace), or `"agent:<caller>"` (personal links).
- **Strength scale (`0..5`):** `5` = reading one without the other misleads; `3–4` = causal consequence or shared decision; `1–2` = topical relation; `0` = co-occurrence only (do not link).
- **Explanatory `why`:** A concise one-line rationale explaining *why* the target memory is useful from the source.
- **1-hop strength-tiered activation:** On recall, each returned memory attaches its strongest followable outgoing neighbors without adding or reordering primary hits:
  - Strength `5`: up to 15 neighbors (safety rail)
  - Strength `3–4`: up to 8 neighbors
  - Strength `1–2`: at most 1 fallback neighbor, *only* when no stronger links exist
  - Equal-strength ties break by cosine similarity to the current query vector.
  - Neighbors respect caller visibility, exclude retired/folded targets, substitute superseded targets in-slot with their live visible chain tip (`stands_for_superseded: 1`), and surface `linked_total` / `linked_hidden` when capped or owned by unfollowed scopes.
- **Formation link queue (`link_queue`):** Every `memory_save` enqueues candidate pairs connecting the new memory to its top-3 nearest neighbors (`near`) and the author's up to 2 recent saves within 6 hours (`recent`), capped at 500 per owner. Agents review and settle pairs in batches via `memory_link_queue_settle`; machines never fabricate permanent edges unilaterally.

---

## 6. Non-Destructive Supersession, Retirement & Deduplication

### 6.1 Supersession & Stand-In Semantics

`memory_supersede(stale_id, superseded_by, actor, reason, machine=False)` enforces five invariants:

1. **Mandatory reason & actor:** Empty reasons are refused; every mark, proposal, and unmark is appended to `memory_supersessions`.
2. **Acyclic graph:** Self-supersession and cycle-creating pointers are refused.
3. **Memory-date ordering:** Ordering compares `COALESCE(session_date, date(created_at))` (not save time, so retrospective extractions preserve historical order); an earlier-dated successor succeeds with an explicit warning.
4. **Evidence-gated automation:** When `machine=True`, the server writes `superseded_by` directly *only* if the successor explicitly cites `#<stale_id>` in its title or body; otherwise it writes `proposed_superseded_by` for agent confirmation.
5. **Invisible when stale, transparent on inspection:** Default searches exclude superseded rows and elevate their cycle-safe chain tip (`ChainTips`) into the stale row's slot with `sim = max(own_sim, stale_sim)` and `stands_for_superseded: <count>`. Direct `memory_query(ids=...)` or `include_superseded=True` returns the historical row alongside its full `corrected_by` chain and `current_truth_id`.

### 6.2 Reversible Archival, Rewrite History & Duplicate Folding

- **Retire / unretire (`memory_retire`, `memory_unretire`):** Sets `retired_at/by/reason` to de-index a row from all search and link surfaces without deleting its text, links, embeddings, or history. Unretiring restores byte-exact state.
- **Rewrite / restore (`memory_rewrite`, `memory_restore`):** Archives the prior `(title, content, mem_type)` into `memory_history` before updating and re-embedding; refuses to rewrite a live supersession target unless `force=True`.
- **Duplicate folding (`memory_fold`, `memory_unfold`):** Marks confirmed duplicates with `duplicate_of` to suppress them from similarity surfaces while surfacing `folded_duplicates` on the held row. Unfolding writes a permanent `(new_id, held_id)` row to `dedupe_overrides`.

---

## 7. Procedural Memory & 3-Field Freshness

Procedures live in `procedures` + `proc_embeddings` with three first-class types:

- `procedure`: an operational recipe (recommended sections: `USE WHEN`, `PRECONDITIONS`, `STEPS`, `FAILURE MODES`, `VERIFY`).
- `constraint`: an empirically observed barrier.
- `retired_constraint`: a barrier that turned out not to exist or was lifted, carrying `retired_reason` so agents do not rediscover outdated impossibility claims.

### Three-Field Freshness

1. **`verified_on`:** Timestamp of the last empirical execution (`proc_verify(..., ok=True)` or `proc_save(..., verified_now=True)`). Editing content via `proc_update` *never* updates `verified_on`—an edit is an unproven claim until run.
2. **`depends_on`:** Comma-separated dependency descriptors (`path:...`, `url:...`, `proc:...`, `host:...`) checked separately in `proc_dep_checks` per host so reachability checks never masquerade as execution verification.
3. **`last_known_negative`:** When a `constraint` wall was last actually tested (`ok=False`). An aged negative is rendered as an invitation to re-test the barrier.

### Loud Misses

`proc_ask()` never returns silent emptiness. If no candidate clears the similarity floor (`min_sim`), it returns `miss: true` with an explicit statement that absence of a record is neither proof of impossibility nor clearance, alongside demoted `nearest_neighbours` carrying title and freshness only (never content, preventing formatting from persuading an agent to follow an unrelated procedure).

---

## 8. Boundary Hygiene: Content, Credential & Argument Guards

### Index-Time and Serve-Time Suppression

Two shared predicates run at *both* `embed_and_store` (index time) and retrieval (`memory_surprise_search`, `recall`, `check_these`):

1. **`has_content(text)` (`MIN_CONTENT_ALNUM = 5`):** Rejects rows with fewer than 5 Unicode alphanumeric characters (punctuation dividers, bare code fences, one-letter stubs) whose near-empty vectors sit anomalously close to arbitrary queries.
2. **`CredentialGuard`:** Suppresses rows matching credential tags (`secret`, `api-key`, `credential`, `passphrase`, `bot-token`, `api-token`, `access-token`, `-token-class`—deliberately excluding bare `"token"` so prose about tokenizers or token budgets remains searchable) or high-confidence secret patterns (`sk-ant-`, `ghp_`, `github_pat_`, `xoxb-`, `AKIA`, `-----BEGIN`, `AIza`, bot token regexes). Declined rows still persist in SQLite and open cleanly via explicit `memory_query(ids=...)` or tag search; suppressed rows during retrieval are counted in `screened_credentials` and `screened_empty`.

### Strict FastMCP `_CheckedArgs` Wrapper

By default, FastMCP validates tool parameters with Pydantic `extra="ignore"`. A misspelled filter (for example, `namesapce="engineering"` instead of `namespace="engineering"`) is silently dropped, executing an unfiltered query and returning a success-shaped wrong answer.

`smart_memory.server` replaces `func_metadata.ArgModelBase` with `_CheckedArgs` (`extra="forbid"`) prior to tool decoration. When validation fails, a wrapping model validator collapses missing, unknown, and mistyped parameters into a single self-healing error message enumerating every valid parameter (marking required fields with `*`) and ending with `"Nothing was done."`

---

## 9. Portability & Verification

Because the entire store is a standard SQLite 3 database with explicit triggers, foreign keys, and IEEE-754 float32 BLOBs:

- Any external script, SQLite browser, or alternative-language MCP server (Go, TypeScript, Rust) can read, inspect, back up, or serve the exact same `.db` file.
- The reference package requires only `mcp>=1.0.0` at runtime and ships a deterministic `HashEmbedder` plus pure-Python vector math fallback, enabling complete offline verification of every invariant in under one second.
