# `llm-switchboard`

A lightweight, zero-dependency OpenAI-compatible switchboard in pure Python 3.10+ stdlib that fronts **local Ollama**, **local vLLM / llama.cpp / SGLang**, and **cloud OpenAI-compatible providers** behind one HTTP door.

See [WHITEPAPER.md](WHITEPAPER.md) for the full architectural specification, invariants, wire contracts, failure boundaries, and language-agnostic reimplementation notes.

## Why a switchboard (and not a gateway framework)?

`llm-switchboard` resolves model names, enforces a small set of load-bearing transport invariants, forwards requests, and streams responses through. It deliberately contains **no queue, no scheduler, no database, no response cache, and zero third-party runtime dependencies**.

### Core engineering features

1. **Structural local/cloud isolation** — Cloud requests classify and return before any local GPU claim check or local serving code is reachable. A local exclusive job never blocks parallel cloud API calls, and cloud calls never touch local GPU state.
2. **Reasoning-budget floor (`STARVE_FLOOR`)** — Models flagged `starves: true` (or Ollama models advertising `thinking`) have under-budgeted `max_tokens` raised to a configurable floor (default `6000`), announcing the adjustment via `X-Switchboard-Max-Tokens-Raised`. Larger caller budgets are always preserved.
3. **Served-not-card `context_length` introspection** — `GET /v1/models` reports actual served context windows with explicit provenance (`live (/api/ps)` → configured `measured_context` → omitted, never model-card claims; `max_model_len` or llama.cpp `meta.n_ctx` for local OpenAI-compatible ports; explicit `published` provenance for cloud rows).
4. **Streaming & non-streaming empty-`<think></think>` SSE filter** — Strips leading whitespace-only `<think></think>` artifacts emitted by local OpenAI-compatible servers (even when split across arbitrary SSE deltas) while preserving real reasoning traces and all other replies byte-for-byte.
5. **Ollama graded `reasoning_effort` + tool-call NDJSON-to-SSE bridge** — Translates `reasoning_effort` (`low` / `medium` / `high`) to native Ollama `/api/chat` (`think`), converting OpenAI/Ollama tool-call argument dialects in both directions, forwarding `seed`, `temperature`, and `max_tokens`, preserving verbatim `finish_reason` (never fabricating `"stop"` when absent), and reshaping NDJSON streams into OpenAI SSE.
6. **Explicit `Connection: close` on unchunked SSE** — Closes the TCP socket cleanly when an unchunked SSE stream ends so HTTP/1.1 keep-alive clients reading to EOF never hang after `data: [DONE]`.

## Quick start

```bash
# Run with built-in defaults (binds 127.0.0.1:8330)
export OPENAI_API_KEY="sk-..."
python3 switchboard.py

# Or copy and customize the example config
cp switchboard.example.json switchboard.json
python3 switchboard.py --config switchboard.json

# Offline classification sanity check (does not bind a port)
python3 switchboard.py --selftest
```

### Example requests

```bash
# Health check
curl http://127.0.0.1:8330/health

# Unified local + cloud model catalog
curl http://127.0.0.1:8330/v1/models

# Cloud chat completion (bypasses any local GPU claim)
curl http://127.0.0.1:8330/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"openai/gpt-4o","messages":[{"role":"user","content":"Hello"}]}'

# Local Ollama model with graded reasoning effort (streamed as OpenAI SSE)
curl -N http://127.0.0.1:8330/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3:32b","reasoning_effort":"medium","stream":true,"messages":[{"role":"user","content":"Summarize this"}]}'

# OpenAI Responses API passthrough
curl http://127.0.0.1:8330/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model":"openai/gpt-4o","input":"Hello"}'
```

## HTTP API surface

| Route | Purpose |
|---|---|
| `GET /health` | Service identity, version, backends, auth status, and liveness (unauthenticated) |
| `GET /v1/models` | Live local Ollama + vLLM/llama.cpp + configured cloud model list with capabilities and `context_length` provenance |
| `POST /v1/chat/completions` | Streaming and non-streaming OpenAI chat completions |
| `POST /v1/responses` | Pure passthrough for the OpenAI Responses API (rewrites `model` only) |

### Model namespace

| Backend | Public ID format | Resolution rule |
|---|---|---|
| Cloud | `vendor/model` (e.g. `openai/gpt-4o`, `gemini/gemini-2.5-pro`) | Exact match in `cloud_models` |
| vLLM / llama.cpp / SGLang | `vllm/<served_id>` | Live port probe across `vllm_ports` at request time |
| Ollama | `<tag>` or `vendor/<tag>` | Exact match against `/api/tags` (no fuzzy family substitution) |

## Configuration

Load a JSON config via `--config /path/to/switchboard.json` or `SWITCHBOARD_CONFIG`. See [switchboard.example.json](switchboard.example.json) for the full schema.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `SWITCHBOARD_CONFIG` | *(unset)* | Path to JSON configuration file |
| `SWITCHBOARD_HOST` | `127.0.0.1` | Bind address (`127.0.0.1` by default for safety) |
| `SWITCHBOARD_PORT` | `8330` | Listen port |
| `SWITCHBOARD_API_KEY` | *(unset)* | Optional Bearer token required on `/v1/*` routes (constant-time `hmac.compare_digest`) |
| `SWITCHBOARD_OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama base URL |
| `SWITCHBOARD_VLLM_PORTS` | `8000,8001,8002` | Comma-separated local OpenAI-compatible server ports |
| `SWITCHBOARD_STARVE_FLOOR` | `6000` | Minimum `max_tokens` applied to `starves: true` models on `/v1/chat/completions` |
| `LOCAL_GPU_CLAIM_FILE` | *(unset)* | Optional JSON claim lock file gating local backends (`{"holder": "...", "reason": "..."}`) |
| `SWITCHBOARD_ENV_FILE` | *(unset)* | Optional `.env` file consulted for provider API keys |
| `SWITCHBOARD_KEYS_FILE` | *(unset)* | Optional JSON key map (`{"OPENAI_API_KEY": "..."}`) consulted for provider API keys |
| `SWITCHBOARD_EGRESS_REDACTOR` | *(unset)* | Optional module name or `.py` path implementing egress secret redaction |

### Credential lookup & rotation

Upstream provider keys are never sent by callers. For each cloud model's `api_key_env` (and optional `provider` alias), `KeyStore` checks:

1. Process environment (`os.environ`)
2. Optional dotenv file (`SWITCHBOARD_ENV_FILE` or `api_key_files.dotenv`)
3. Optional JSON keys file (`SWITCHBOARD_KEYS_FILE` or `api_key_files.json`)

Resolved keys are cached in memory only. On an upstream `401` or `403`, the switchboard forces one reload from environment/disk and retries once; if no key is found locally, it returns `503 key_unavailable` identifying the local configuration fault without contacting the upstream.

## Optional local GPU claim gate

When `LOCAL_GPU_CLAIM_FILE` is set and the file exists (e.g. `{"holder": "eval-run-1", "reason": "exclusive benchmark"}`):

- Local Ollama and vLLM requests without a matching `X-GPU-Holder: eval-run-1` header receive `503 gpu_claimed`.
- Requests carrying the exact matching `X-GPU-Holder` header pass through.
- **Cloud requests bypass the gate completely** and continue routing in parallel.
- Unreadable or malformed claim files **fail open** (logging `GUARD-ERROR` to stderr) so a corrupt lock file never wedges local serving.

When `LOCAL_GPU_CLAIM_FILE` is unset (the default), the gate is a no-op.

## Security & remote access

- Binds **`127.0.0.1`** by default so upstream provider keys are not exposed on LAN or Docker interfaces.
- When binding to a LAN or tailnet address (`--host 0.0.0.0`), set `SWITCHBOARD_API_KEY` to enforce constant-time Bearer authentication on all `/v1/*` endpoints.

### Pairing with `egress-redactor`

`llm-switchboard` includes a clean optional hook compatible with [`egress-redactor`](https://github.com/tedinoue/ai-utilities/tree/main/egress-redactor) (zero hard dependency):

```bash
export SWITCHBOARD_EGRESS_REDACTOR="/path/to/ai-utilities/egress-redactor/egress_redactor.py"
python3 switchboard.py
```

When enabled, non-streaming JSON responses pass through `redact_response_obj(...)` and streaming SSE responses pass through `SSERedactor(...)` before leaving the switchboard.

## Running tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
```

All tests run completely offline against local loopback mock HTTP servers.

## License

MIT — see [../LICENSE](../LICENSE).
