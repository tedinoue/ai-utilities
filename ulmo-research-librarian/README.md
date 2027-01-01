# `ulmo-research-librarian`

Architecture whitepaper, sanitized drop-in prompt & tool contract, and zero-dependency deterministic quote verifier (`quote_check.py`) for building an in-house local research librarian on desktop or workstation hardware.

With this four-pillar harness (raw un-summarized search, split fetch/read via `web_fetch` + `find_in_page`, footnote-first generation, and deterministic `quote_check` on write), a local 30B model on a single 128 GB unified-memory machine rose from **9%–36%** to **79%–92%** blind-judged claim support at zero per-token API cost.

See [WHITEPAPER.md](WHITEPAPER.md) for the full rationale, empirical benchmarks across eight configurations, operational & security controls, and architectural trade-offs.

## Contents

| Path | Description |
|---|---|
| [`WHITEPAPER.md`](WHITEPAPER.md) | Complete architecture specification, why to run an in-house research librarian, measured benchmark & five-mode live audit results, and what didn't earn its keep. |
| [`prompts/system_prompt.md`](prompts/system_prompt.md) | Sanitized, drop-in system prompt parameterized with `{{LIBRARIAN_NAME}}` (librarian remit, footnote-first contract, conflict reporting, refusal rules, `quote_check` repair loop). |
| [`prompts/tool_schemas.json`](prompts/tool_schemas.json) | OpenAI-compatible function-calling schemas for `web_search`, `web_fetch`, `find_in_page`, `read_more`, `verify_identifier`, `write_report`, and optional `local_search`. |
| [`quote_check.py`](quote_check.py) | Pure Python stdlib deterministic quote verifier (library + CLI) that runs in <5 ms inside `write_report`. |
| [`tests/test_quote_check.py`](tests/test_quote_check.py) | Unit test suite for `quote_check.py`. |

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Quick start

### 1. Wire `quote_check.py` into your `write_report` tool

```python
from quote_check import QuoteChecker

checker = QuoteChecker()

# Record each source when web_fetch (or web_search) runs:
checker.add_source(url, fetched_plain_text)

# Run deterministically when the model calls write_report(name, markdown):
result = checker.check(report_markdown)
# {
#   "checked": 24,
#   "matched": 24,
#   "matches": [{"quote": "...", "sources": ["https://..."]}],
#   "unmatched": [],
#   "sources_checked": ["https://..."]
# }
```

Or run one-shot verification on a dictionary of `{url: text}`:

```python
from quote_check import quote_check

result = quote_check(report_markdown, {"https://example.org/paper": page_text})
```

### 2. Run `quote_check.py` from the command line

```bash
python3 quote_check.py \
  --report ./report.md \
  --source "https://example.org/paper=./fetched_paper.txt"
```

Exits `0` when every checked quote matches (`matched == checked`), or `1` when one or more quotes are unmatched.

### 3. Drop the prompt & tool schemas into any OpenAI-compatible local server

1. Load [`prompts/system_prompt.md`](prompts/system_prompt.md) and substitute `{{LIBRARIAN_NAME}}`, `{{TODAY_DATE}}`, and `{{REPORT_DIR}}`.
2. Pass [`prompts/tool_schemas.json`](prompts/tool_schemas.json) as `tools` to vLLM, llama.cpp, SGLang, Ollama, or any OpenAI-compatible chat-completions endpoint with `stream: true` and an activity-based socket timeout (90–120 s of inactivity rather than a fixed wall-clock cap).
3. Implement `web_fetch` to store full cleaned text under session handles (`r1`, `r2`, ...) returning a 4,000-character preview, `find_in_page` to search stored handles by offset, and `write_report` to return `checker.check(text)` directly in the tool response so the model repairs any unmatched quotes before finishing.
