# `garble-guard`

Pure Python 3.10+ standard-library detector for **degenerate LLM token-collapse and `U+FFFD` replacement-character floods** — in both batch text and live streaming generation, with zero third-party dependencies.

See [WHITEPAPER.md](WHITEPAPER.md) for the full architectural specification, mathematical detection rules, streaming state machine, hard negative-control boundaries, and recovery integration pattern.

## Why `garble-guard`?

Local and quantized inference engines (especially sparse MoE models or long-context KV-cache runs) can occasionally enter a degenerate decoding loop: emitting thousands of characters of alternating subword fragments (`lylydydyappalyly...`) and broken-UTF-8 replacement characters (`U+FFFD`). Left unchecked, a single degenerate reply burns minutes of generation latency and poisons the conversation history for subsequent turns.

`garble-guard` provides one fast, deterministic, linear-time structural check that catches this failure signature within the first ~160–400 characters while staying silent on repetitive source code, keyword-argument calls, SQL, JSON, Markdown tables, Base64/hex blobs, minified JavaScript, and non-Latin scripts.

## Quick start

### 1. Batch check

```python
import garble_guard as gg

hit = gg.garbled(model_output)
if hit is not None:
    print(hit["at"], hit["reason"], hit["sample"])
```

`garbled(text, start=0)` returns `None` when clean, or:

```python
{
    "reason": "repeating short letter fragments (period-2 61%, top-5 letter pairs 88%)",
    "at": 0,
    "sample": "...",  # first 80 characters of the triggering window
}
```

### 2. Streaming check (`O(WINDOW)` memory)

Feed chunks as tokens arrive from SSE or an inference client; abort immediately on the first hit:

```python
import garble_guard as gg

guard = gg.Stream()
chunks = []

for piece in upstream_text_chunks():
    hit = guard.feed(piece)
    if hit is not None:
        # Abort upstream request, discard partial output, do not append to history
        raise RuntimeError(f"Degenerate output at char {hit['at']}: {hit['reason']}")
    chunks.append(piece)

hit = guard.finish()
if hit is not None:
    raise RuntimeError(f"Degenerate short output: {hit['reason']}")

clean_text = "".join(chunks)
```

`Stream` evaluates the exact same 160-character windows (stride 80) as `garbled()` while holding only `O(WINDOW + len(piece))` characters in memory. Once triggered, `guard.hit` is sticky across subsequent `feed()` and `finish()` calls.

### 3. CLI usage

```bash
# Scan a file
python3 garble_guard.py output.txt

# Pipe text via stdin with machine-readable JSON output
printf '%s' "$MODEL_TEXT" | python3 garble_guard.py --json

# Incremental streaming scan over a large file
python3 garble_guard.py --stream --chunk-size 1024 large_transcript.txt
```

CLI exit codes:

| Exit code | Meaning |
|---|---|
| `0` | Clean (no degenerate window found) |
| `1` | Degenerate output detected |
| `2` | Invalid arguments or file I/O error |

Invalid raw UTF-8 byte sequences piped via stdin or read from a file are decoded with `errors="replace"` into `U+FFFD`, so corrupt byte streams are caught automatically by Rule (a).

## Detection rules (summary)

On each 160-character window (stride 80; minimum 40 characters for short texts), flag when **either**:

1. **Rule (a) — Replacement-character flood:** `U+FFFD` makes up `>= 2%` of the window.
2. **Rule (b) — Subword fragment collapse:**
   - Alphabetic characters (`str.isalpha()`) make up `>= 55%` of the window, **and**
   - Restricted strictly to contiguous alphabetic runs (`[^\W\d_]+`) of length `>= 6`, there are `>= 40` letter triples (`w[i-2:i+1]`), **and**
   - `>= 30%` of those triples satisfy `w[i] == w[i - 2]` (period-2 self-similarity), **and**
   - The 5 most frequent letter bigrams inside those runs account for `>= 50%` of all bigrams in those runs.

## Recommended recovery pattern

When `garbled()` or `Stream.feed()` returns a hit inside a router or agent loop:

1. **Stop generation immediately** (close the upstream stream).
2. **Discard the degenerate output** — never append it to message history, or subsequent turns will condition on it.
3. **Retry once** with the clean history.
4. **Escalate on repeat:** If the retry degenerates again, suspect corrupted prefix/KV cache state on the inference server (e.g. flush the server cache before retrying again) rather than looping indefinitely.

## Scope & non-goals

`garble-guard` detects a specific structural failure signature (replacement-character floods and alternating subword fragment loops). It is **not** a general text-quality evaluator and deliberately does not flag coherent word-level repetition, semantic drift, or fluent hallucinations.

## Running tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
```

## License

MIT — see [../LICENSE](../LICENSE).
