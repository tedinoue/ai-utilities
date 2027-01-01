# Canonical Scholarly Identifier Verification & Retrieval for LLM Research Workflows

## 1. Problem & Threat Model

Large language models operating in literature-review, summarization, and technical-writing pipelines exhibit four recurring citation failure modes:

1. **Syntactically valid fabricated identifiers:** A DOI (`10.1038/s41586-024-...`), PMID, or arXiv ID matches the exact grammar of a real registry entry but does not exist.
2. **Real identifier attached to the wrong paper (cross-wire hallucination):** The model recalls a genuine, high-citation DOI or arXiv ID and pairs it with a different paper's authors, title, or year. A naive "HTTP 200 check" passes completely because the identifier resolves.
3. **Silent false rejection from flaky infrastructure:** A verification script treats HTTP `429 Too Many Requests`, socket timeouts, or upstream `503` responses identically to a wrong citation, poisoning automated pipelines into rejecting valid references whenever an upstream index rate-limits the caller.
4. **Indexing-latency blind spots:** Secondary aggregators (Semantic Scholar, Crossref, PubMed) lag behind newly posted preprints by days to weeks. Querying only published-work indexes produces false nulls for recent arXiv or bioRxiv papers.

`paper-verify` solves these failure modes deterministically at the boundary — using zero third-party dependencies and zero LLM-as-a-judge calls — by separating **retrieval** (`paper_api.py`) from **epistemically strict verification** (`verify_identifiers.py`).

---

## 2. Core Design Invariants

1. **Strict 3-way verdicts (`confirmed` / `mismatch` / `could_not_verify`):**
   Every verification returns one of three mutually exclusive states mapped to distinct process exit codes:
   - `confirmed` (`exit 0`): The canonical authority returned a valid record **and** every provided expectation (author, title, year) matched.
   - `mismatch` (`exit 1`): The canonical authority returned a valid record whose metadata **contradicted** one or more expected fields.
   - `could_not_verify` (`exit 2`): The lookup could not be completed (HTTP `429`, `5xx`, `TimeoutError`, `URLError`, `OSError`, malformed JSON/XML, zero-byte response, unindexed/404 record, or unrecognized identifier type).

   In batch runs, exit-code precedence is strictly `1 (mismatch) > 2 (could_not_verify) > 0 (all confirmed)`. A transient rate limit or timeout **never** masquerades as a fabricated citation, and an unverified reference **never** silently passes as `0`.

2. **Outage vs. empty-result separation in search:**
   `PaperClient.search()` walks a four-backend chain (`Semantic Scholar -> Crossref -> PubMed -> arXiv`) tracking an `answered` flag that flips `True` only when a backend returns a valid response (empty or non-empty). Returning `[]` guarantees at least one live index answered; if every backend fails, `search()` raises `PaperFetchError` so callers never record a network outage as "no papers exist."

3. **Zero hardcoded identity or credentials:**
   Polite-pool contact information (`mailto`) is opt-in via `PAPER_API_EMAIL` or `--mailto`. When unset, the client emits a generic `User-Agent: paper-verify/1.0` and omits Crossref `mailto=` query parameters.

4. **Deterministic normalization without false-positive substring collisions:**
   Author and title matching normalize Unicode diacritics, Latin ligatures, inline HTML/JATS markup, punctuation, dashes, and whitespace while preserving token boundaries on author surnames.

---

## 3. Identifier Grammar & Canonical Source Routing

### Auto-detection & normalization

`normalize_id(identifier)` classifies and canonicalizes five identifier classes in unambiguous priority order:

| Type | Accepted forms | Canonical form |
|---|---|---|
| `doi` | `10.xxxx/...`, `doi:...`, `https://doi.org/...`, `http://dx.doi.org/...` | `10.xxxx/...` |
| `pmc` | `PMCxxxxxxx`, `pmc:xxxxxxx`, `PMCID:PMCxxxxxxx` | `PMCxxxxxxx` |
| `arxiv` | `YYMM.NNNN[N][vN]`, `archive[.SC]/YYMMNNN[vN]`, `arxiv:...`, `https://arxiv.org/(abs\|pdf)/...` | Bare ID (version preserved; stripped on `id_list` query) |
| `isbn` | ISBN-13 (`978`/`979` + 10 digits) and ISBN-10 (9 digits + `[0-9X]`), optional hyphens/spaces or `isbn:` prefix | Uppercase digits/`X` without hyphens |
| `pmid` | 1–12 digits or `pmid:...` | Bare digits |

Checking ISBN-13 (13 digits with `978`/`979` prefix and check-digit validation) and ISBN-10 (hyphens, trailing `X`, leading `0`, or valid mod-11 checksum) before bare `pmid` prevents 10- and 13-digit book identifiers from being misrouted to PubMed.

### Routing tables

**Verification (`verify_identifiers.py`)** queries each identifier's authoritative source directly rather than an aggregator:

| Type | Canonical endpoint | Format |
|---|---|---|
| `doi` | `https://doi.org/<doi>` (`Accept: application/json`) | Crossref / Handle CSL-JSON |
| `pmid` | `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=<pmid>&retmode=json` | NCBI JSON |
| `pmc` | `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pmc&id=<num>&retmode=json` | NCBI JSON |
| `arxiv` | `https://export.arxiv.org/api/query?id_list=<bare_id>` | Atom XML |
| `isbn` | `https://openlibrary.org/isbn/<clean_isbn>.json` (+ `/authors/*.json` fallback) | Open Library JSON |

**Metadata retrieval (`paper_api.py`)** layers direct primary registries with Semantic Scholar fallback and places arXiv last in the search chain so preprints younger than aggregator indexing latency remain discoverable:

- `fetch(doi)`: `bioRxiv/medRxiv` (when prefix is `10.1101/`) → `Crossref` → `Semantic Scholar`
- `fetch(pmid)`: `PubMed (efetch XML)` → `Semantic Scholar`
- `fetch(pmc)`: `PubMed Central (esummary JSON)` → `Semantic Scholar`
- `fetch(arxiv)`: `arXiv export API` → `Semantic Scholar`
- `fetch(isbn)`: `Open Library`
- `search(query)`: `Semantic Scholar` → `Crossref` → `PubMed` → `arXiv`

---

## 4. Per-Host Polite Rate Limiting & Retry Policy

Upstream registries enforce heterogeneous rate limits:

| Host | Minimum interval | Rationale |
|---|---|---|
| `eutils.ncbi.nlm.nih.gov` | `1.0 s` | NCBI E-utilities policy for unauthenticated requests |
| All other hosts | `0.2 s` | Polite pacing across Crossref, arXiv, bioRxiv, Open Library, Semantic Scholar |

State is tracked per hostname via `time.monotonic()` so requests to one registry never stall requests to another. In `paper_api.py`, HTTP `429` responses retry with exponential backoff (`2s`, `4s`) up to `max_retries` before raising `PaperFetchError`. In `verify_identifiers.py`, failed fetches immediately resolve to `could_not_verify` (`exit 2`) with the upstream error reason intact.

---

## 5. Fuzzy Metadata Matching Algorithm

Citations written by humans or LLMs frequently differ from canonical registry strings in orthography, punctuation, or publication-stage dating while still referring to the exact same work.

### Text normalization

Both expected and resolved strings pass through a deterministic pipeline:

1. Strip inline HTML/JATS tags (`<[^>]+>`).
2. Fold non-decomposing Latin characters (`ß -> ss`, `ø -> o`, `æ -> ae`, `œ -> oe`, `ł -> l`, `đ -> d`, `ð -> d`, `þ -> th`).
3. Apply Unicode `NFKD` decomposition and drop combining marks (`unicodedata.category(c) == "Mn"`).
4. Apply `.casefold()`.
5. Replace runs of non-alphanumeric characters (hyphens, en/em dashes, curly quotes, colons, embedded newlines) with single ASCII spaces.

### Field-specific rules

- **Author (`match_author`):** Matches the normalized expectation against the normalized author string on **token boundaries** (`(?<!\w)...(?!\w)`), with a secondary apostrophe-elided pass (`O'Connor` ↔ `O’Connor` ↔ `OConnor`). This accepts diacritic variants (`García` ↔ `Garcia`, `Müller` ↔ `Muller`), hyphenated surnames (`García-López` ↔ `Garcia Lopez` ↔ `Lopez`), while rejecting false substring hits such as `Li` inside `Elizabeth` or `Chen` inside `Gretchen`.
- **Title (`match_title`):** Normalized substring match, tolerating partial title fragments, smart quotes, en/em dashes (`Self-Supervised` ↔ `Self–Supervised`), JATS italics, and multi-line arXiv whitespace.
- **Year (`match_year`):** Collects **all** valid years reported by the registry (`published-print`, `published-online`, `issued`, `created` on Crossref; `pubdate`, `epubdate` on NCBI; `published`, `updated` on arXiv). Under default strict mode (`year_tolerance=0`), citing either the online-first year (`2023`) or print-issue year (`2024`) passes when both appear in the record. Callers comparing a preprint identifier against a later journal citation can explicitly pass `--year-tolerance 1` to allow ±1 year drift without relaxing verification for larger discrepancies.

---

## 6. Upstream API Quirks Handled by Design

Real scholarly APIs exhibit several "well-formed emptiness" failure modes where a broken request returns HTTP `200` and syntactically valid output that looks like a clean miss:

1. **arXiv `http://` redirect to empty body:** Calling `http://export.arxiv.org/api/query` returns a `301` redirect that can produce a zero-byte body on clients that do not follow it cleanly, parsing as zero entries. `paper-verify` strictly uses `https://export.arxiv.org/api/query` and explicitly rejects empty/whitespace-only bodies as transport failures.
2. **arXiv error sentinel in `<id>`, not `<title>`:** Malformed `id_list` queries return HTTP `200` with an Atom `<entry>` whose `<id>` points into `http://arxiv.org/api/errors#...`. Checking `<id>` for `api/errors` catches every API error while avoiding false positives on legitimate papers whose titles start with the word `"Error"`.
3. **arXiv unencoded boolean operators:** Unencoded spaces around `AND` in `search_query` cause arXiv's parser to treat clauses as `OR`. All query parameters are encoded through `urllib.parse.urlencode`.
4. **arXiv version suffixes:** Querying `id_list` with the `vN` suffix stripped ensures versioned (`2308.08708v2`) and unversioned (`2308.08708`) lookups resolve consistently while retaining the version reported by the Atom `<id>`.
5. **Crossref date-parts fallback chain:** Online-only articles omit `published-print`. Each fallback step in `published-print -> published-online -> issued -> created` must default to a falsy value (`None` / `{}` / `[]`) — never a truthy sentinel like `[[]]` — so online-only papers do not silently drop their publication year.
6. **bioRxiv / medRxiv required `10.1101/` segment:** The details endpoint `https://api.biorxiv.org/details/{server}/10.1101/{suffix}/na/json` requires the literal `10.1101/` path segment; omitting it causes the server to parse the suffix as a date range and return HTTP `200` with an empty `collection`.
7. **Open Library indirect author keys:** The `/isbn/<isbn>.json` endpoint often omits `by_statement` and returns opaque author references (`{"key": "/authors/OL...A"}`). Both retrieval and verification fall back to fetching `/authors/<key>.json` when direct author strings are absent.
