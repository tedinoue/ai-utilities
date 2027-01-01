# `egress-redactor`

Pure Python standard-library egress secret redactor for LLM routers and proxies. Scrubs high-confidence credentials from both **non-streaming JSON responses** and **live SSE streams** (OpenAI and Anthropic formats), including reasoning traces and tool-call arguments — even when a secret is split across arbitrary streaming chunks.

See [WHITEPAPER.md](WHITEPAPER.md) for the threat model, streaming holdback algorithm, regex catalogue, and language-agnostic design specification.

## Run tests

```bash
python3 -m unittest test_egress_redactor.py -v
```

## Usage

### 1. Plain text

```python
from egress_redactor import redact_text

clean, hits = redact_text(model_output, model="my-local-model")
```

### 2. Non-streaming JSON response (OpenAI or Anthropic)

```python
from egress_redactor import redact_response_obj

clean_obj, hits = redact_response_obj(response_json, path="/v1/chat/completions")
```

Scrubs `choices[*].message.{content, reasoning_content, reasoning}`, `choices[*].message.tool_calls[*].function.arguments`, legacy `choices[*].text`, and Anthropic `content[*].{text, thinking, input}`.

### 3. Live SSE stream in an HTTP proxy

```python
from egress_redactor import RedactingStreamWriter

writer = RedactingStreamWriter(self.wfile, model=model_name, path="/v1/chat/completions")
for chunk in upstream_response:
    writer.write(chunk)
writer.finish()
```

Or directly via `SSERedactor`:

```python
from egress_redactor import SSERedactor

redactor = SSERedactor(model="my-model", path="/v1/chat/completions")
for raw_chunk in upstream_chunks:
    safe_bytes = redactor.feed(raw_chunk)
    if safe_bytes:
        downstream.write(safe_bytes)
downstream.write(redactor.finish())
```

### 4. Exact-match local tokens

Point `EGRESS_SECRET_FILES` at colon-separated token files (e.g. internal service bearer tokens) or call `reload_custom_tokens()`:

```bash
export EGRESS_SECRET_FILES="$HOME/.cache/my_api_token:$HOME/.cache/internal_secret"
```

Loaded values are matched strictly in memory and replaced with `[REDACTED:custom_token]` before generic regex rules run. Secret bytes are **never** written to stderr or the JSONL audit log.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `EGRESS_SECRET_FILES` | *(unset)* | Colon-separated paths to secret token files loaded into memory for exact literal matching |
| `EGRESS_REDACT_LOG` | `~/.cache/egress_redactions.jsonl` | Metadata-only JSONL audit log (`ts`, `kind`, `model`, `path`, `field`) |
