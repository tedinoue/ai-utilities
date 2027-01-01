# `paper-verify`

Pure Python standard-library toolkit for fetching scholarly metadata (`paper_api.py`) and verifying academic citations against canonical registries with strict 3-way verdicts (`verify_identifiers.py`).

Supports **DOIs**, **PMIDs**, **PMCIDs**, **arXiv IDs** (modern and legacy, with or without version suffixes), and **ISBN-10 / ISBN-13** — with zero third-party runtime dependencies.

See [WHITEPAPER.md](WHITEPAPER.md) for the hallucinated-citation threat model, 3-way epistemic verdict semantics, canonical source routing, per-host rate limiting, and upstream API quirks.

## Run tests

All unit tests run completely offline using `unittest.mock`:

```bash
python3 -m unittest discover -s tests -v
```

## Quick start

### 1. Fetch & cite papers (`paper_api.py`)

```bash
# Auto-detect identifier type (DOI, PMID, PMC, arXiv, or ISBN) and fetch metadata
python3 paper_api.py fetch 10.3389/fpsyg.2015.00500
python3 paper_api.py fetch 25844066
python3 paper_api.py fetch PMC4387509
python3 paper_api.py fetch 2308.08708v2
python3 paper_api.py fetch 978-0-670-02543-5

# Machine-readable JSON output
python3 paper_api.py fetch 10.3389/fpsyg.2015.00500 --json

# Formatted citation string or abstract only
python3 paper_api.py cite 10.3389/fpsyg.2015.00500
python3 paper_api.py abstract 2308.08708

# Free-text search with automatic fallback (Semantic Scholar -> Crossref -> PubMed -> arXiv)
python3 paper_api.py search "attention schema theory" --limit 5
```

### 2. Verify a single citation (`verify_identifiers.py`)

```bash
# Explicit identifier flag
python3 verify_identifiers.py \
  --doi 10.3389/fpsyg.2015.00500 \
  --expect-author "Graziano" \
  --expect-title "Attention Schema" \
  --expect-year 2015

# Auto-detect identifier type with --id
python3 verify_identifiers.py \
  --id 2308.08708v2 \
  --expect-author "Butlin" \
  --expect-year 2024 \
  --year-tolerance 1
```

Supported flags: `--id` (auto-detect), `--doi`, `--pmid`, `--pmc`, `--arxiv`, `--isbn`, `--expect-author`, `--expect-title`, `--expect-year`, `--year-tolerance N`, `--json`, and `--mailto`.

### 3. Batch-verify a bibliography

Create `refs.json`:

```json
[
  {"type": "doi",   "id": "10.3389/fpsyg.2015.00500", "expect_author": "Graziano", "expect_title": "Attention Schema", "expect_year": 2015},
  {"type": "pmid",  "id": "25844066",                 "expect_author": "Tononi",   "expect_year": 2015},
  {"type": "pmc",   "id": "PMC4387509",               "expect_author": "Koch",     "expect_year": 2015},
  {"type": "arxiv", "id": "2308.08708",               "expect_author": "Butlin",   "expect_title": "Consciousness"},
  {"type": "isbn",  "id": "978-0-670-02543-5",        "expect_author": "Dehaene",  "expect_year": 2014}
]
```

Run batch verification:

```bash
python3 verify_identifiers.py --batch refs.json
python3 verify_identifiers.py --batch refs.json --json
```

If `"type"` is omitted on an entry, `verify_identifiers.py` auto-detects it from `"id"`. Individual entries may also include `"year_tolerance": 1` to permit ±1 year drift between preprint and journal publication dates.

### 4. Python library usage

```python
from paper_api import PaperClient
from verify_identifiers import verify_record, STATUS_CONFIRMED

client = PaperClient()  # honors PAPER_API_EMAIL if set
paper = client.fetch("10.3389/fpsyg.2015.00500")

verdict = verify_record(
    "doi",
    "10.3389/fpsyg.2015.00500",
    expect_author="Graziano",
    expect_year=2015,
)
assert verdict["status"] == STATUS_CONFIRMED
```

## Exit code contract

### `verify_identifiers.py`

| Exit code | Verdict | Meaning | Action |
|---|---|---|---|
| `0` | `confirmed` | Every identifier resolved at its canonical registry and matched all expected fields | Safe to accept |
| `1` | `mismatch` | At least one identifier resolved to a real record whose author, title, or year **contradicted** the citation | Reject or fix the citation |
| `2` | `could_not_verify` | Zero confirmed mismatches, but at least one lookup could not complete (HTTP 429, 5xx, timeout, network error, 404/unindexed, or parse error) | Retry or inspect manually — **do not** treat as a proven fabrication |

In batch mode, `mismatch` (`1`) outranks `could_not_verify` (`2`), which outranks `confirmed` (`0`).

### `paper_api.py`

| Exit code | Meaning |
|---|---|
| `0` | Success |
| `1` | Usage or unrecognized identifier error |
| `2` | Record not found (or no abstract available) |
| `3` | Transport, timeout, rate-limit, or total-backend-outage error |

## Environment variables & polite-pool contact

| Variable | Default | Purpose |
|---|---|---|
| `PAPER_API_EMAIL` | *(unset)* | Optional contact email included in `User-Agent: paper-verify/1.0 (mailto:<email>)` and Crossref `mailto=` query parameters for faster polite-pool routing. Can also be passed via `--mailto`. |

When `PAPER_API_EMAIL` is unset and `--mailto` is omitted, requests send a generic `User-Agent: paper-verify/1.0` with no `mailto` parameter.
