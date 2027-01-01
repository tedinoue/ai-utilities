# Deterministic Streaming Detection of Degenerate LLM Token Collapse

## 1. Problem & Failure Mode

Autoregressive language models served locally — particularly quantized checkpoints, sparse Mixture-of-Experts (MoE) architectures, and long-context servers using aggressive prefix or KV-cache reuse — can enter a **degenerate decoding attractor** mid-generation. Instead of coherent prose or code, the decoder emits an open-ended stream of:

1. **Broken UTF-8 byte-fallback tokens** that decode to the Unicode Replacement Character (`U+FFFD`, ``).
2. **Alternating short subword fragments** fused into long uninterrupted alphabetic runs (e.g. `lylydydyappalylydydydy...`) interspersed with stray whitespace or punctuation.

This failure mode creates two compounding operational hazards:

- **Latency and compute burn:** Because the loop rarely emits an EOS token, a streaming client or agent loop blocks until `max_tokens` or a multi-minute HTTP timeout expires.
- **History poisoning:** If the truncated or completed garbage is appended to the conversation transcript or tool history, subsequent turns attend over the degenerate tokens and are far more likely to collapse again.

A guard on the generation boundary must detect this signature **deterministically, cheaply, and mid-stream** so the caller can abort within the first few hundred characters, discard the partial turn, and recover cleanly.

---

## 2. Core Design Requirements & Invariants

A generation-path detector sits inside the hot loop of every streaming reply and tool-call argument stream. It must satisfy five invariants simultaneously:

1. **Signature detection, not quality judgment:** The detector checks for the deterministic presence of a known structural fault (`U+FFFD` density and subword period-2/bigram collapse). It does not invoke a secondary LLM or heuristic "coherence score."
2. **Zero false positives on repetitive structured text:** Developer workloads routinely generate deeply indented `keyword=keyword` source code, underscore-delimited snake_case identifiers (`cov_ytyp`, `cov_ypyp`), Markdown tables, ASCII dividers, Base64/hex payloads, SQL statements, JSON arrays with repeated keys, URLs, minified JavaScript, and non-Latin scripts. None of these may trigger a false abort at any window offset.
3. **Exact batch/stream parity:** Incremental `Stream.feed()` / `Stream.finish()` must evaluate the exact same window slices and return the exact same `{"reason", "at", "sample"}` verdict as batch `garbled(text)` regardless of how upstream SSE chunks are split.
4. **Linear time and bounded streaming memory:** Each window evaluation runs in `O(WINDOW)` time (amortized `O(n)` total for an `n`-character output) with `O(WINDOW + chunk_size)` peak memory in streaming mode — never buffering a megabyte-scale reply.
5. **Zero third-party dependencies:** Pure Python 3.10+ standard library (`collections`, `re`) with no regex backtracking risk (`[^\W\d_]+` is strictly linear-time).

---

## 3. Detection Algorithm

Text is scanned using fixed-size overlapping windows:

| Constant | Value | Role |
|---|---|---|
| `WINDOW` | `160` | Characters per evaluated window |
| `STRIDE` | `80` | Step size between consecutive window starts (50% overlap) |
| `MIN_WINDOW` | `40` | Minimum window length below which no verdict is emitted |

Using 50% overlap (`STRIDE = WINDOW / 2`) ensures that a burst of degenerate text beginning midway through one window is centered inside the very next window, 80 characters later.

Each candidate window `w` (`len(w) >= MIN_WINDOW`) is tested against two ordered rules. The first rule that fires returns a diagnostic string; otherwise `window_hit(w)` returns `None`.

### Rule (a): Replacement-Character Flood

$$\frac{\text{count}(\text{U+FFFD},\, w)}{|w|} \ge \texttt{FFD\_MIN} \quad (\texttt{FFD\_MIN} = 0.02)$$

- **Why `2%`:** Legitimate UTF-8 prose or code contains zero `U+FFFD` characters, or at most an isolated Mojibake glyph when quoting corrupted input (1 glyph in 160 chars is `0.625%`; even 3 glyphs in 160 chars is `1.875%`). A broken byte-level BPE decoding loop emits `U+FFFD` repeatedly, reaching `>= 4` replacement characters in a 160-character window (`>= 2.5%`) almost immediately.
- **Short-circuit order:** Rule (a) runs before Rule (b) so replacement-character floods are caught even when whitespace or broken symbols pull alphabetic density below Rule (b)'s threshold.

### Rule (b): Letter-Run Period-2 & Bigram Collapse

Rule (b) catches clean-UTF-8 subword loops (zero `U+FFFD` characters) by requiring **all five** conjunctive conditions to hold on window `w`:

1. **Letter-heavy window (`LETTERS_MIN = 0.55`):**
   $$\frac{|\{c \in w : c.\text{isalpha}()\}|}{|w|} \ge 0.55$$
   Excludes whitespace-heavy indentation, numeric arrays, ASCII rulers (`====`, `----`), Markdown tables, hex dumps, and punctuation-dense code or JSON.

2. **Long contiguous alphabetic runs (`RUN_MIN = 6`):**
   Extract all maximal matches of `[^\W\d_]+` (Unicode letters only — no whitespace, punctuation, digits, or underscores) whose length is at least `6`.
   - **Design rationale:** Degenerate subword loops concatenate short letter fragments directly without spaces or underscores, creating long alphabetic runs (`lylydydyappalyly...`). By contrast, repetitive code consists primarily of short tokens separated by whitespace, punctuation, or underscores (`form=form, fields=fields`, `cov_ytyp`, `cov_ypyp`, `self.assertEqual`). Restricting measurement to runs of length `>= 6` makes spaces, punctuation, digits, and short snake_case segments invisible to the repetition statistics.

3. **Sufficient sample size (`TRIP_MIN = 40`):**
   Define the set of triple-end positions across qualifying runs $R$:
   $$T = \{ i \mid r \in R,\; r.\text{start} + 2 \le i < r.\text{end} \}$$
   Require $|T| \ge 40$.
   - **Design rationale:** Prevents small-sample noise from a handful of long words (e.g. a single repetitive identifier or two long English words) from skewing ratios inside a mostly normal window.

4. **Period-2 self-similarity (`P2_MIN = 0.30`):**
   $$p_2 = \frac{|\{i \in T : w[i] = w[i - 2]\}|}{|T|} \ge 0.30$$
   - **Design rationale:** Alternating 2-letter fragments (`lyly`, `dydy`, `abab`) or 1-letter runs (`aaaa`) satisfy `w[i] == w[i - 2]` across a high fraction of positions (typically `50%–75%` in observed token collapses). In normal natural language and source code, `p_2` is typically `< 8%`; even rhythmic repetition of longer words (`abcdefabcdef`) has period `>= 6` rather than period `2`.

5. **Low bigram entropy / top-5 bigram concentration (`TOP5_MIN = 0.50`):**
   Collect all adjacent letter pairs (bigrams) strictly within the qualifying runs $R$:
   $$B = [\, w[i:i+2] \mid r \in R,\; r.\text{start} \le i < r.\text{end} - 1 \,]$$
   Require the 5 most frequent distinct bigrams to cover at least `50%` of $|B|$.
   - **Design rationale:** Ensures the period-2 signal is driven by collapse onto a tiny vocabulary of recurring letter pairs rather than coincidental local alternations spread across many distinct words.

---

## 4. Streaming State Machine

`Stream` implements the exact sliding-window schedule of `garbled(text, start=0)` with bounded memory:

```
State:
  _buf: str         # unconsumed tail, len(_buf) < WINDOW between feed() calls
  pos: int          # absolute character offset of _buf[0] in the stream
  _judged_any: bool # whether at least one full WINDOW has been evaluated
  hit: dict | None  # first hit (sticky once set)

feed(piece):
  if hit is not None: return hit
  if not piece: return None
  _buf += piece
  while len(_buf) >= WINDOW:
      _judged_any = True
      if (why := window_hit(_buf[:WINDOW])) is not None:
          hit = {"reason": why, "at": pos, "sample": _buf[:80]}
          return hit
      _buf = _buf[STRIDE:]
      pos += STRIDE
  return None

finish():
  if hit is not None: return hit
  if not _judged_any:
      if (why := window_hit(_buf)) is not None:
          hit = {"reason": why, "at": 0, "sample": _buf[:80]}
  return hit
```

### Properties

- **Chunk-size invariance:** Feeding a string 1 byte/character at a time, in random SSE deltas, or in one call produces the exact same sequence of `WINDOW`-character slices at offsets `0, 80, 160, ...` and the exact same `at`, `reason`, and `sample`.
- **Sticky hit:** Once `hit` is populated, `Stream` performs zero additional concatenation or scanning on any subsequent `feed()` or `finish()` call.
- **Bounded memory:** After every clean full window, the leading `STRIDE` (80) characters are discarded. Between calls, `len(_buf) <= WINDOW - 1` (159 characters), regardless of whether the generation emits 1 KB or 100 MB.

---

## 5. Hard Negative-Control Boundaries

Each class of legitimate but structurally repetitive output is excluded by specific gates in the rule pipeline:

| Input class | Why naive detectors trip | Gate(s) that protect it |
|---|---|---|
| Deeply indented `keyword=keyword` code (e.g. `form=form, fields=fields, exclude=exclude`) | High character/space repetition; low overall entropy | `RUN_MIN = 6` ignores spaces, `=`, `,`, and short identifiers; `P2_MIN` & `TOP5_MIN` fail on normal words |
| Snake-case numeric code (`cov_ytyp`, `cov_ypyp`, `cov_ytyt`) | Repeating short character fragments across nearby tokens | `[^\W\d_]+` splits at `_`, so every 3–4 letter segment is `< RUN_MIN` (`6`) and contributes 0 triples |
| Markdown tables, ASCII banners (`===`, `---`), hex dumps, numeric lists | Extreme character repetition (`===`) and low bigram diversity | `LETTERS_MIN = 0.55` rejects non-alphabetic windows immediately |
| Base64 blobs | High alphabetic density, long runs | Digits/`+`/`/` break runs; pseudorandom bytes have low `p_2` and flat bigram distribution |
| JSON arrays with repeated keys, SQL queries, URLs | Repeated structural tokens and key names | Quotes, colons, slashes, underscores, and spaces break runs; normal key words fail `P2_MIN` |
| Minified JavaScript | Dense continuous text with short repeated variable names | Punctuation (`;`, `(`, `)`, `,`, `.`, `{`, `}`) splits short identifiers below `RUN_MIN = 6` |
| Non-Latin scripts (Japanese, Cyrillic, Greek, Arabic, Hangul) | Naive ASCII-only filters miscount letters or break on multi-byte UTF-8 | `str.isalpha()` and Unicode-aware `[^\W\d_]+` handle all Unicode scripts natively; normal prose fails `P2_MIN` |
| Ellipsis, laughter, filler (`"..."`, `"ha ha ha"`) | Short alternating tokens (`ha `) | Spaces split `"ha"` below `RUN_MIN = 6`; dots fail `LETTERS_MIN` |

---

## 6. Integration & Recovery Pattern

In an inference gateway, agent runner, or streaming proxy:

1. **Attach one `Stream` per output channel:** Monitor `content`, `reasoning_content` / `thinking`, and `tool_calls[*].function.arguments` independently. Tool-call JSON arguments are a common hideout for degenerate loops because models can begin emitting valid JSON (`{"file_path": "...", "content": "`) and collapse inside the string value.
2. **Abort and discard on hit:** Close the upstream HTTP response immediately upon a non-`None` return from `feed()`. Do **not** persist the partial degenerate text into conversation state.
3. **Single clean retry, then cache-flush escalation:** Retry the turn once against the uncontaminated history. If the retry also hits `garble-guard`, treat the inference engine's prefix/KV cache as suspect (invalidate or flush the engine cache if supported, or fail loudly to the caller) rather than entering an infinite retry loop.

---

## 7. Failure Boundaries & Non-Goals

Explicit boundaries of what `garble-guard` does **not** detect:

1. **Coherent word-level loops and semantic repetition:** A model repeating `"I need to check the file. I need to check the file."` uses valid English words separated by spaces; individual words have low period-2 letter similarity and will pass. Catching sentence-level loops requires a separate n-gram/phrase loop detector.
2. **Period >= 3 pure-alphabetic loops with diverse bigrams:** A synthetic loop like `"abcdefabcdef..."` repeated continuously has `p_2 = 0%` (period 6) and will pass Rule (b). The detector specifically targets the period-2 subword-collapse signature and `U+FFFD` floods.
3. **Fluent nonsense / hallucination:** Grammatically normal word salad or factually false prose is out of scope by design.
4. **Sub-window trailing tail on long outputs:** For outputs of length `>= WINDOW` (160), only complete 160-character windows at offsets `0, 80, 160, ...` are evaluated. Up to `WINDOW - 1` (159) trailing characters after the final full window start are not evaluated as a partial window; in practice, real decoding loops run for thousands of characters and cross the next full window boundary within milliseconds.
5. **Short-prefix dilution in single-window excerpts:** If 100 characters of clean JSON or prose precede 60 characters of gibberish, the `[0:160]` window may fall below threshold; as soon as generation reaches character 240, the `[80:240]` window shifts squarely onto the gibberish and fires.

---

## 8. Runtime Footprint & Language-Agnostic Portability

- **Complexity:** `O(n)` time over an `n`-character text; `O(WINDOW)` (`160` chars) working memory in streaming mode. A 1 MB scan completes in well under one second in pure CPython.
- **Porting to Go, Rust, or TypeScript:** The core logic is ~50 lines with no library dependencies beyond Unicode alphabetic classification (`unicode.IsLetter` in Go, `char::is_alphabetic` in Rust, `/\p{L}+/gu` in TypeScript/JS) and counting `U+FFFD` codepoints (`rune` / `char` / codepoint slices — always measure window length in Unicode scalar values, not raw UTF-8 bytes, so multi-byte scripts keep consistent thresholds).
