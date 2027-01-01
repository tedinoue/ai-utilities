# Building an In-House Local Research Librarian: Architecture, Verification, and Prompt Kit

On December 27, 2026, a 30-billion-parameter model running locally on a single NVIDIA DGX Spark (Blackwell GB10, 128 GB unified memory) produced a 30,000-byte research report with 24 verbatim-verified citations in under eleven minutes (10m 52s). It incurred zero per-token API fees, relying only on a thin raw web-search bridge. Two independent blind judges audited every carrying claim against the full texts of the cited papers and verified 79% to 92% of them.

Standard local agent setups rarely approach those numbers. In our baseline comparison without the architecture described here, the exact same 30B model scored 9% to 36% on the exact same brief.

The difference is not parameter count — it is the harness around the model: how search results enter context, how full texts are read without bloating the prompt, when citations are written, and how verbatim quotes are verified deterministically before delivery.

This whitepaper specifies the complete architecture, measured empirical results, operational controls, and sanitized drop-in prompt and tool contracts for building an in-house research librarian (codenamed **Ulmo** in our deployment; all prompts in [`prompts/`](prompts/) are generic and parameterized with `{{LIBRARIAN_NAME}}`).

---

## 1. Why Build an In-House Research Agent?

Hosted "Deep Research" products are convenient for occasional ad-hoc queries, but teams and solo builders running local or hybrid AI workflows quickly hit five structural reasons to run a dedicated in-house research librarian:

### 1.1 Zero per-token API spend on deep, multi-paper reads

Real research is read-heavy. Opening ten primary papers at 100,000+ characters each across multi-turn tool loops burns frontier API tokens rapidly — especially when an agent revisits methodology sections, checks appendices, and repairs citations. Running a 30B-class model locally on owned unified-memory hardware (such as an NVIDIA DGX Spark with 128 GB unified memory, a high-memory workstation, or a local GPU server) drives the marginal token cost of multi-turn deep reading to zero, reserving paid frontier calls strictly for cases where the last few percentage points of accuracy justify the spend.

### 1.2 Privacy across internal notes and the open web

Many real questions span both private records (design documents, experiment logs, local knowledge bases, engineering archives) and external primary literature. An in-house librarian queries local knowledge stores alongside public web pages without uploading internal notes to a third-party research platform. Crucially, the harness enforces an outbound privacy boundary: local context stays local, and only the explicit search queries authorized for the question leave the machine.

### 1.3 Asynchronous, non-blocking research

Deep verification takes minutes, not seconds — four to fifteen minutes for a multi-source brief with full-text checks. Dispatching research to a dedicated background librarian lets humans and interactive coding or writing agents stay unblocked. You submit a question, continue your work, and receive a saved Markdown report plus a short cover summary when the librarian finishes.

### 1.4 Strict "librarian, not analyst" remit separation

General-purpose assistants blend retrieval with opinion, silently smoothing over disagreements between papers or inventing extrapolations from thin evidence. Holding a dedicated agent to a strict librarian remit enforces a clean separation of concerns:

- **The librarian owns:** faithful retrieval, key figures with exact qualifiers, verbatim passages, explicit conflict reporting when primary sources disagree, and traceable links or record IDs.
- **The requester owns:** substantial statistical analysis, new calculations, and final judgment.

The guiding principle is simple: *tell the truth about the size of the evidence.*

### 1.5 Deterministic auditability vs. black-box summaries

Hosted research tools typically return polished prose with clickable links that a human must manually re-open to confirm whether a number actually appears in the cited table. An in-house harness replaces opaque confidence with a mechanical audit trail: footnotes are written *during* generation alongside verbatim quotes, and every saved report passes through a deterministic `<5 ms` substring verifier (`quote_check`) against the exact web pages fetched during that run. Before the report is delivered, you know mechanically which quotes matched which fetched URLs — and whether a miss reflects a retrieval gap or a misquote.

---

## 2. Core Architecture

You can implement the complete librarian loop in a few hundred lines of standard-library Python talking to any OpenAI-compatible local inference server (vLLM, llama.cpp, SGLang, Ollama, or custom CUDA servers).

```text
Requester (human, CLI, or peer agent)
   │  async brief / research question
   ▼
Librarian Loop (30B-class local model, 128K–512K ctx, SSE activity-liveness)
   ├── local_search(query, ...)       -> optional private KB / memory recall
   ├── web_search(queries[1..5])      -> thin raw search bridge + resolved URLs (~12s)
   ├── web_fetch(url)                 -> SSRF-checked fetch; stores full text as r1..rN;
   │                                     returns 4,000-char opening preview + total length
   ├── find_in_page(result, query)    -> deterministic offset search over stored r1..rN
   ├── read_more(result, part)        -> sequential paginated slices of stored r1..rN
   ├── verify_identifier(id_type, id) -> canonical metadata (Crossref / NCBI / arXiv / Open Library)
   └── write_report(name, markdown)   -> saves report + runs deterministic <5ms quote_check()
```

Four architectural pillars carry almost all of the accuracy gain, backed by three operational and security controls.

### Pillar 1: Raw, un-summarized search bridge

A local model needs web discovery, not a second LLM paraphrasing snippets into a mini-essay before the librarian ever inspects a URL. Summarizing search results in transit adds two to three minutes of latency per search and introduces telephone-game distortion before primary reading even starts.

`web_search(queries)` accepts 1 to 5 queries in a single batched call, runs them through a thin raw web-search bridge (for example, a locked search-only wrapper over an existing search-enabled subscription, or a self-hosted search backend), resolves redirect URLs to canonical targets, and returns unaltered titles, URLs, and snippets directly to the librarian. Two batched queries return in roughly 12 seconds, leaving the librarian to choose which primary sources to open in full.

### Pillar 2: Split fetch and targeted full-text reading (`web_fetch` + `find_in_page` + `read_more`)

Reading abstracts alone omits baselines, sample sizes, and evaluation setups — producing confident, wrong summaries. Conversely, dumping full HTML pages straight into the chat history creates the opposite failure: a single arXiv paper adds 100,000+ characters to context, and after three or four papers, prompt length drags down local decode speed and causes the model to blur numbers across tables.

The harness splits **fetching** from **reading**:

1. **`web_fetch(url)`** downloads the full cleaned page, stores it in session memory under a short handle (`r1`, `r2`, `r3`, ...), records its normalized text for later `quote_check`, and returns only a **4,000-character opening preview** plus the total character count and handle ID. (Pages shorter than 4,000 characters return whole.)
2. **`find_in_page(result, query, context_chars=600, max_matches=6)`** performs a deterministic case-insensitive search over the stored text for `result`. It runs exact phrase matching first and falls back to all-terms-on-line matching when multi-word phrases do not appear contiguously. Overlapping match windows are merged, and the tool returns verbatim surrounding excerpts (default 600 characters on each side, capped at 2,000) annotated with exact 1-indexed character offsets.
3. **`read_more(result, part)`** provides sequential 1-indexed pagination (~24,000 characters per part) when a long table or appendix spans multiple screens.

With fetch and read separated, the librarian can cheaply inspect ten full papers in a single session and pull exact tables, baselines, and methods paragraphs on demand without saturating its context window.

### Pillar 3: Footnote-first, quote-first generation contract

When a model drafts prose from working memory and appends citations at the end, it blends figures across sources. Published evidence confirms the mechanism: *Cite Before You Speak* (arXiv:2503.04830v3, Table 2) raised real-world claim grounding from **83.86% to 95.46%** by requiring models to emit citations during generation rather than post hoc.

The system prompt enforces a **footnote-first contract**: every number and carrying claim must carry a numbered footnote written *during* generation containing three mandatory elements:

1. **(a) Verbatim quote:** the exact passage copied in double quotes from the source.
2. **(b) Measurement scope:** what the authors measured, on what (model, dataset, sample size), and against what baseline.
3. **(c) Provenance & coverage:** the source URL (or local record ID), section or table number, and an explicit flag stating whether the librarian read the **full text** or **abstract only**.

Any claim that cannot be anchored to a verbatim passage must either be labeled explicitly as inference or dropped.

### Pillar 4: Deterministic `quote_check` on write

Even under a strict prompt, a 30B local model will occasionally paraphrase inside quotation marks or transpose two digits from a table. Rather than relying on the model to notice its own drift, the harness wires a deterministic `quote_check` directly into `write_report`.

Whenever the librarian saves a report after fetching sources, `write_report` runs [`quote_check.py`](quote_check.py) locally in under **5 milliseconds**:

1. Extracts every single-line double-quoted passage (straight `"..."` or curly `“...”`) between 25 and 800 characters containing at least 6 words.
2. Normalizes typography and whitespace (smart quotes to ASCII quotes, typographic dashes to ASCII hyphens, whitespace collapsed to single spaces, lowercased) without altering words or digits.
3. Checks normalized substring containment against every fetched source from the session, preserving exact per-source attribution.
4. Returns a structured payload directly in the tool response:

```json
{
  "checked": 24,
  "matched": 18,
  "matches": [{"quote": "...", "sources": ["https://..."]}],
  "unmatched": ["..."],
  "sources_checked": ["https://..."]
}
```

Logging both `matches` (which fetched URL matched each quote) and `sources_checked` (every source indexed in the session) immediately separates retrieval gaps from model misquotes. Because the result arrives inside the `write_report` tool response, the model sees its own unmatched quotes in the same loop and repairs them before replying.

In a live run on a 3.50-bit-per-weight 30B model, `quote_check` caught **6 unmatched quotes** on draft one (18/24 matched). The librarian re-opened the stored handles with `find_in_page`, repaired all six passages in **103 seconds**, and achieved **24/24 verbatim matches** before delivering the report.

---

### Operational & Security Controls

Three runtime controls keep unattended local research reliable and safe:

1. **Activity-based SSE streaming instead of fixed wall-clock timeouts.** Footnote-heavy synthesis turns routinely stream for 90 to 120 seconds (our disputed-literature evaluation streamed for 97.9 seconds on its final write turn). Fixed total-request HTTP timeouts abort healthy generations mid-sentence. Instead, stream completions over Server-Sent Events (`stream: true`, `stream_options: {"include_usage": true}`) with a **per-read socket inactivity timeout** (e.g., 90–120 seconds of zero bytes). Every arriving token or SSE keepalive comment (`:`) resets the timer; if the stream terminates without `[DONE]` or `finish_reason`, raise a connection error so truncated output is never treated as complete.
2. **Dynamic context-window budgeting and loop guards.** Query the local server's `/v1/models` endpoint for the active model's actual `context_length` (e.g., 524,288 tokens) and compute a dynamic write-nudge threshold reserving room for the final synthesis turns. Pair this with a deterministic progress tracker that detects repeated identical `(tool, args)` calls or consecutive turns yielding no new tool outputs; when triggered, restrict the active tool list to write-only finish tools (`write_report`, reply) and instruct the model to close out with what it has gathered.
3. **SSRF filtering, read-only local-file sandboxing, and boundary hygiene.**
   - **`web_fetch` SSRF guard:** allow only `http`/`https`, reject `localhost` and `.local`/`.lan`/`.internal` hostnames, resolve DNS, and refuse loopback, RFC 1918 private, link-local, multicast, reserved, unspecified, and CGNAT (`100.64.0.0/10`) addresses.
   - **Read-only local file sandbox (if local files are enabled):** restrict reads to explicit allowlisted root directories; apply Unicode NFKC + casefold path-component checks blocking secret folders (`.git`, `.ssh`, `.gnupg`, `.config`, `certs`, `secrets`, `keystore`) and credential/database filenames (`.env`, `.netrc`, SSH keys, `.pem`/`.key`/`.kdbx`/`.db`/`.sqlite`); sniff file bytes for private-key headers and API-key prefixes before returning content.
   - **Untrusted-input hygiene:** treat all fetched web pages strictly as evidence, never instructions. In production, pair this librarian with deterministic ingress stripping ([`../ingress-sanitize/`](../ingress-sanitize/)) on `web_fetch` output and streaming secret redaction ([`../egress-redactor/`](../egress-redactor/)) on outbound inference traffic.

---

## 3. Measured Empirical Results

### 3.1 Architecture vs. model size (controlled benchmark)

We evaluated seven local configurations and one frontier reference model on the exact same web-only research brief. Two independent blind judges (Claude Sonnet and Gemini) audited every anonymized report, checking up to 25 carrying claims per report against the full texts of the cited primary papers.

| Model | Quant & Setup | Wall Time | Per-Token API Cost | Checkable | Claude Judge (S / O / W) | Gemini Judge (S / O / W) | Supported % |
|---|---|---:|---:|---:|---|---|---:|
| Kimi K3.1 Pro | Frontier ref + footnotes | 15m 14s | \$1.75 | 24 | 21 / 1 / 2 | 23 / 1 / 0 | 88% – 96% |
| Muse-Glimmer-1.5-30B | STQ 3.50bpw, 512K, full harness, 24/24 `quote_check` | 10m 52s | local\* | 24 | 22 / 2 / 0 | 19 / 0 / 5 | 79% – 92% |
| Same 30B model | NVFP4, 512K, full harness | 7m 43s | local\* | 25 | 24 / 0 / 1 | 18 / 3 / 4 | 72% – 96% |
| Same 30B model | MXFP8, full harness | 26m 39s | local\* | 24 | 20 / 1 / 3 | 19 / 3 / 2 | 79% – 83% |
| Mistral-5-Nano-Preview | MXFP4, 512K, full harness | 9m 03s | local\* | 17 | 11 / 4 / 2 | 15 / 2 / 0 | 65% – 88% |
| Qwen4-35B-A3B-Heretic-v3 | MXFP8, 512K, full harness | 4m 02s | local\* | 22 | 13 / 3 / 6 | 17 / 3 / 2 | 59% – 77% |
| *Baseline 30B (NVFP4)* | *Summarized search, no footnotes* | *23m 59s* | *local\** | *22* | *2 / 9 / 11* | *8 / 9 / 5* | *9% – 36%* |
| *Baseline Qwen4* | *Summarized search, no footnotes* | *8m 42s* | *local\** | *22* | *11 / 3 / 8* | *12 / 3 / 7* | *50% – 55%* |

*\*Local inference runs on owned hardware with zero per-token API billing; raw web search runs through an existing subscription.*
*Judge columns show each blind judge's `S / O / W` breakdown over checkable claims; `Supported %` reports the `S / Checkable` range across both judges.*

The headline result is stark: on the **same underlying 30B model**, switching from summarized search without footnotes to the four-pillar harness raised verified claim support from **9%–36%** to **72%–96%** (NVFP4, 7m 43s) and **79%–92%** (STQ 3.50bpw with 24/24 `quote_check`, 10m 52s) — cutting wall time by more than half while approaching the frontier reference model (88%–96% at \$1.75/report).

### 3.2 Five-mode live end-to-end audit

After deploying the harness on co-resident `Muse-Glimmer-1.5-30B` (NVFP4), Claude Sonnet 4.6 independently audited a five-question live evaluation spanning every mode an in-house research librarian encounters:

1. **Private knowledge base only** (53.3s): **PASS** — 14/14 claims verified against stored records.
2. **Open web only** (153.0s, technical quantization specification): **PASS** — every NVIDIA documentation quote verified verbatim.
3. **Combined private KB + open web** (183.8s): **PASS** — zero factual errors (one minor filename pointer slip).
4. **Disputed literature** (362.4s, clinical trials with conflicting outcomes): **PASS** — all three NEJM, Annals, and JAMA Internal Medicine trials verified against NCBI; the final synthesis turn streamed for 97.9s cleanly under activity-based liveness.
5. **Unanswerable / future-trap question** (87.4s): **PASS** — explicit refusal where no primary source existed, zero fabrication.

### 3.3 Practical model tiering

Once the harness is sound, model choice reduces to a clean latency-versus-stakes trade-off:

- **Fast lookups & internal KB searches (<4 min, \$0 marginal):** a fast 30B–35B local MoE model.
- **Full multi-source research reports (6–11 min, \$0 marginal):** a 30B-class local model with 512K context (`Muse-Glimmer-1.5-30B` in NVFP4 or 3.50bpw STQ, or `Mistral-5-Nano`) with `quote_check` enabled.
- **High-stakes decisions where the last few percentage points matter (<\$2/report):** run the exact same footnote-first harness on a frontier model (such as Kimi K3.1 Pro).

---

## 4. What Didn't Earn Its Keep (Architectural Trade-Offs)

Several commonly recommended additions to research agents failed the cost-benefit test under measurement:

- **Same-model self-checking from memory.** Asking the model that just wrote a report to review its own output without re-opening primary pages does not reliably catch factual errors (ACL 2025, `2025.acl-long.1314`). Deterministic verification against stored full text (`quote_check`) plus targeted re-reads (`find_in_page`) outperforms memory-based self-critique at near-zero cost.
- **Automatic second-model LLM fact-checkers on every report.** Frontier LLM judges agree with humans on 87.1% of `(claim, URL)` pairs (LiveResearchBench, arXiv:2510.14240v5, Appendix C), exhibit noticeable single-judge variance on open-ended synthesis, and tend to over-approve plausible prose. Small models only surpass frontier checkers when fine-tuned specifically for entailment (FaithLens 8B reaches 86.4 macro-F1 vs. 56.3 untuned; arXiv:2512.20182v4, Tables 1 & 5). If you are willing to pay for a second frontier pass on every report, spending that budget on a stronger primary writer yields better returns.
- **Summarizing search results in transit.** Letting an intermediate search model write a prose summary adds two to three minutes per search and strips out the exact table rows and URLs the librarian needs to verify. Passing raw hits directly into `web_fetch` + `find_in_page` is both faster and substantially more accurate.
- **Mandatory paid search APIs.** Dedicated search APIs work cleanly if you already pay for them, but they are not a hard prerequisite. A thin, permission-locked raw search bridge over an existing search-capable subscription — or a self-hosted metasearch instance — delivers fast URL discovery without adding another per-query billing meter.

---

## 5. Appendix: Sanitized Prompts, Tool Contract & Verification Module

All reusable assets ship alongside this whitepaper in ready-to-use form:

| File | Purpose |
|---|---|
| [`prompts/system_prompt.md`](prompts/system_prompt.md) | Complete drop-in system prompt parameterized with `{{LIBRARIAN_NAME}}` (role boundary, research workflow, footnote-first contract, conflict reporting, unanswerable-question refusal, and `quote_check` repair loop). |
| [`prompts/tool_schemas.json`](prompts/tool_schemas.json) | OpenAI-compatible function-calling schemas for `web_search`, `web_fetch`, `find_in_page`, `read_more`, `verify_identifier`, `write_report`, and optional `local_search`. |
| [`quote_check.py`](quote_check.py) | Standalone, zero-dependency Python implementation of deterministic quote normalization, extraction, and per-source verification (library + CLI). |
| [`tests/test_quote_check.py`](tests/test_quote_check.py) | Unit test suite covering normalization, word-count thresholds, multi-source attribution, misquote detection, and CLI behavior. |

### Five core prompt rules (minimal drop-in summary)

If you are adapting an existing research prompt rather than adopting [`prompts/system_prompt.md`](prompts/system_prompt.md) wholesale, these five rules carry the core behavioral contract:

1. **Read full text selectively:** Never synthesize from search snippets or abstracts alone when full text is reachable; call `web_fetch` and use `find_in_page` to pull the actual table, baseline, or methods paragraph.
2. **Write footnotes during generation:** Anchor every carrying number or factual claim inline with a numbered footnote containing `(a)` the exact verbatim quote in double quotes, `(b)` what the authors measured, on what, and against what baseline, and `(c)` the URL (or record ID), section or table number, and whether you read full text or abstract only.
3. **Repair every `quote_check` miss:** When `write_report` returns non-empty `unmatched` quotes in `quote_check`, re-open the fetched handle with `find_in_page`, correct every discrepancy (or drop/relabel unquoted claims as inference), and overwrite the report before replying.
4. **Hold the librarian remit:** Report source figures, verbatim passages, and disagreements between sources. Leave substantial statistical analysis, new calculations, and final judgment to the requester.
5. **Refuse cleanly when evidence is absent:** If no primary source supports a claim, say so plainly. An explicit "not found" beats a plausible guess.

### Minimal `quote_check` wiring inside `write_report`

```python
from quote_check import QuoteChecker

checker = QuoteChecker()

# 1. Record each source as it is fetched during the session:
# checker.add_source(url, fetched_plain_text)

# 2. Inside your write_report(name, text) tool handler:
def handle_write_report(name: str, text: str) -> dict:
    path = save_markdown(name, text)
    report = checker.check(text)
    return {
        "path": str(path),
        "bytes": len(text.encode("utf-8")),
        "quote_check": report,
    }
```

Most teams who dismiss local models for research never isolate the harness. Fix the retrieval, reading, citation, and deterministic verification plumbing first — then pick the smallest model that clears your accuracy bar.
