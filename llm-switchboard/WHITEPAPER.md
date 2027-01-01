# LLM Switchboard: Architecture & Wire Specification

## 1. Problem & Scope

Applications running across both local GPU inference servers (Ollama, vLLM, llama.cpp, SGLang) and external cloud APIs (OpenAI, Google Gemini, xAI, DeepSeek, OpenRouter) routinely accumulate duplicated transport logic: per-app model tables, scattered API keys, inconsistent reasoning-budget workarounds, and ad-hoc local GPU coordination.

`llm-switchboard` solves this as a **thin HTTP switchboard** rather than a heavyweight proxy framework. Callers speak standard OpenAI wire protocol to one local endpoint and know only a **model ID** — never base URLs, provider credentials, backend dialect quirks, or local GPU lock state.

### Non-goals (by design)

A switchboard resolves, enforces transport invariants, forwards, and streams through. It explicitly does **not** implement:

- Request queuing, scheduling, load balancing, or admission control
- Response caching, port caching, or static model-list caching
- Automatic retry loops (the single forced credential reload on upstream `401`/`403` is the sole retry)
- Multi-tenant billing, rate limiting, or per-caller quota accounting
- Local model lifecycle control (loading, unloading, or evicting weights)

---

## 2. Core Invariants

Every component in the switchboard enforces six load-bearing invariants:

### Invariant 1 — Structural Local/Cloud Isolation

A cloud API request must never read, mutate, or block on local GPU serving state.

This invariant is enforced **structurally, not defensively**: `classify(model_id)` executes first in `POST /v1/chat/completions` and `POST /v1/responses`, and the `klass == "cloud"` branch resolves credentials, forwards to the upstream provider, and `return`s **before** any local port availability check, GPU claim check, or Ollama translation code is reachable.

Consequences:
- `exclusive` is strictly a property of local dedicated serving (`vllm` ports), never of cloud models.
- Holding an exclusive local GPU lock (`LOCAL_GPU_CLAIM_FILE`) blocks contending local requests while leaving parallel cloud calls completely unaffected.

### Invariant 2 — Reasoning-Budget Flooring (`STARVE_FLOOR`)

Certain reasoning models consume their entire `max_tokens` completion budget on internal chain-of-thought tokens and return HTTP 200 with an empty string `content` rather than an error. Because `max_tokens` is a property of the **request** and reasoning-starvation is a property of the **model**, only the switchboard holds both facts at routing time.

Rules on `POST /v1/chat/completions`:
1. Validate `max_tokens` strictly as a JSON number (rejecting strings and booleans with `400 bad_request`).
2. Determine `starves`:
   - `cloud`: configured boolean `starves` on the model entry.
   - `ollama`: `"thinking" in capabilities` from `/api/show`.
   - `vllm`: `False` (declared gap; no automated vLLM reasoning-starvation probe is wired).
3. If `starves` is true and `max_tokens` is absent or `< starve_floor` (default `6000`), rewrite `max_tokens = starve_floor` and emit header:
   ```http
   X-Switchboard-Max-Tokens-Raised: <old>-><new> (starves model would return empty)
   ```
4. **Floor, never override:** caller values `>= starve_floor` are always preserved untouched.
5. **No auto-retry on empty replies:** silently retrying an empty completion masks unflagged starving models from measurement.
6. **`/v1/responses` exemption:** `/v1/responses` uses `max_output_tokens` and acts as a pure passthrough; the switchboard does not parse or alter Responses payloads beyond rewriting `model`.

### Invariant 3 — Served-Not-Card `context_length` Introspection

Model cards frequently advertise architectural maximums (e.g., 1M tokens) while local serving runtimes allocate a much smaller KV-cache window (e.g., 256K tokens). Downstream context-size guards that read model cards silently over-budget.

`GET /v1/models` advertises `context_length` alongside an explicit `context_length_source` provenance string using a strict hierarchy, preferring **absence** over guessed values:

| Backend | Tier 1 (highest priority) | Tier 2 | Tier 3 |
|---|---|---|---|
| **Ollama** | Live loaded allocation from `/api/ps` (`"live (/api/ps)"`) | Operator-measured allocation in `measured_context` (`"measured table (config)"`) | **Omitted** (never inferred from model card) |
| **vLLM / llama.cpp / SGLang** | Live `max_model_len` or llama.cpp `meta.n_ctx` from `/v1/models` (`"live (vllm /v1/models)"`) | **Omitted** | — |
| **Cloud** | Configured value with explicit `context_length_source` (e.g. `"published (OpenAI docs)"`) | **Omitted** | — |

Separating live-measured local allocations from published cloud specifications lets downstream callers treat the two evidence tiers appropriately.

### Invariant 4 — Streaming Empty-`<think></think>` SSE Filter

Some local OpenAI-compatible servers leave a leading empty `<think></think>` block (containing only whitespace) in `content` when thinking is disabled.

For local `vllm` chat completions:
- **Non-streaming:** `strip_empty_think` removes a leading whitespace-only `<think>...</think>` block and leading whitespace after it. Any block containing non-whitespace reasoning, any mid-string `<think>`, or any unterminated tag is returned unchanged.
- **Streaming:** `ThinkStreamFilter` buffers only the opening content deltas while the accumulated text could still match the prefix of `<think></think>` (ignoring whitespace).
  - As soon as a non-matching character arrives (e.g., `"Hi"`, `"<3"`, or `"<think>plan"`), all held raw SSE bytes are flushed **byte-for-byte** and the filter transitions to zero-overhead pass-through.
  - If an empty `<think></think>` completes and trailing content arrives, held content deltas are dropped and the remainder is emitted in the current SSE delta envelope.
  - On `data: [DONE]` or EOF, any still-held opening bytes are flushed unconditionally so truncated streams never lose data.

### Invariant 5 — Ollama Graded `reasoning_effort` & Tool-Call Bridge

Ollama's OpenAI-compatible `/v1/chat/completions` layer handles boolean thinking switches cleanly but can drop graded effort levels (`low`, `medium`, `high`), whereas native `/api/chat` honors `think: "<level>"`.

When routing a `/v1/chat/completions` request to Ollama with `reasoning_effort` (or string `think`) in `{"low", "medium", "high"}`:

1. **Request translation:** Rebuilds the request for native `/api/chat` with `think: <level>`, mapping `max_tokens → options.num_predict`, `temperature → options.temperature`, and `seed → options.seed`.
2. **Inbound tool-call dialect conversion:** Converts OpenAI assistant history `tool_calls[*].function.arguments` from JSON strings to parsed JSON dicts (passing non-tool messages through byte-identically) and forwards the `tools` array intact.
3. **Outbound reshaping (non-streaming & streaming NDJSON → OpenAI SSE):**
   - Maps Ollama `message.thinking` → `reasoning` (`message.reasoning` / `delta.reasoning`).
   - Serializes native `tool_calls` arguments back to JSON strings and assigns `id` (`call_<i>`), `type: "function"`, and streaming `index`.
   - Passes `done_reason` through **verbatim**: absent `done_reason` remains `null` (never fabricated `"stop"`), except when tool calls are present (`finish_reason: "tool_calls"`).
   - Emits `X-Switchboard-Effort-Translated: <level> (reasoning_effort->native think)`.
4. Requests with `reasoning_effort: "none"` or no effort field bypass translation and flow directly through Ollama's `/v1/chat/completions`.

### Invariant 6 — Explicit `Connection: close` on Unchunked SSE

Streaming SSE responses have no `Content-Length` header and are written directly without HTTP chunked transfer encoding. Under HTTP/1.1 persistent connections (`keep-alive`), TCP **EOF is the only end-of-body signal** available to clients that read until EOF rather than stopping on `data: [DONE]`.

Every streaming response (both pass-through `_forward` and translated `_effort_stream`) therefore sets:
- Response header `Connection: close`
- Server handler flag `close_connection = True`

so the TCP socket closes immediately upon stream completion. If an upstream failure occurs *after* SSE headers have been sent, the switchboard writes a single best-effort `data: {"error": {"message": ..., "type": "upstream_error"}}\n\n` event and closes the connection.

---

## 3. Namespace & Resolution

`classify(model_id)` resolves public model identifiers in strict priority order:

1. **Cloud (`cloud_models` exact match):** Public IDs use `vendor/model`. Rewrites `model` to the configured `upstream` ID and resolves the endpoint via `base_url + chat_suffix` (default `/v1/chat/completions`) or `responses_suffix` (default `/v1/responses`).
2. **Local OpenAI-compatible (`vllm/<served_id>`):** Probes all configured `vllm_ports` at request time (`GET /v1/models`) to locate the port serving `<served_id>`. Ports are never cached across requests so container restarts or swaps never route to stale ports. If no port lists the model, returns `503 model_not_served`.
3. **Local Ollama (fallback):** Matches `<model_id>` or `<tail>` (stripping a single `vendor/` prefix) **strictly against live `/api/tags`**. No fuzzy family-prefix substitution is performed; unknown tags pass through verbatim so Ollama returns an explicit `404`.

Note that non-streaming pass-through responses return the upstream body verbatim, so the returned JSON `model` field reflects the upstream model ID. Callers should key state on the requested public ID.

---

## 4. Capability Discovery & Stale-While-Revalidate Probing

Local OpenAI-compatible servers (`vllm_ports`) vary in whether a loaded checkpoint and server flags actually support function calling or vision inputs. Rather than trusting static config flags, `GET /v1/models` measures both capabilities directly:

- **Tools probe:** Sends a minimal forced-tool request (`tool_choice: "required"`, single `ping` tool, `enable_thinking: false`) and checks for a well-formed `ping` tool call.
- **Vision probe:** Sends a 1-token request carrying a 16×16 base64 PNG (`enable_thinking: false`) and checks for HTTP 200 with a non-empty `choices` list.

To prevent cold-cache storms or TTL rollovers from stalling `/v1/models` under heavy GPU load:
- **Per-port deduplication:** Multiple model aliases on the same port share one primary probe.
- **Stale-while-revalidate (SWR):** Cache entries carry a 1-hour TTL (`probe_ttl`). Fresh hits return immediately; stale hits return the cached value immediately while triggering one deduplicated background refresh.
- **Bounded cold wait:** Cold misses execute concurrently in a thread pool capped by `probe_timeout` (default 5s), returning `False` (the safe, non-overpromising fallback) if the probe is still running while letting the background thread finish populating the cache.

---

## 5. Local GPU Claim Gate

When `local_gpu_claim_file` (or `LOCAL_GPU_CLAIM_FILE`) is configured, an exclusive local workload can declare occupancy by writing a JSON file:

```json
{"holder": "eval-suite-1", "reason": "exclusive benchmark run"}
```

Gate semantics:
- **Disabled when unset** — zero filesystem I/O when `local_gpu_claim_file` is empty or omitted.
- **Explicit holder identity** — a caller claiming to be the holder must send header `X-GPU-Holder: <holder>`. Exact match passes; missing or mismatched headers return `503 gpu_claimed` with the active `holder` field and a reminder that cloud models remain unaffected. Identity is never inferred implicitly.
- **Fail-open on corruption** — `FileNotFoundError` means no claim; any JSON parse or I/O error logs `GUARD-ERROR` to stderr and allows the request rather than wedging local inference.
- **Ordering** — vLLM `model_not_served` is evaluated before the claim gate so requests for unloaded models receive an accurate status even during an active claim.

---

## 6. Security Model & Credential Boundaries

### Loopback-first binding and optional Bearer auth

- The switchboard binds to `127.0.0.1:8330` by default.
- When exposed beyond loopback (`--host 0.0.0.0`), set `SWITCHBOARD_API_KEY` to enforce Bearer authentication on all `/v1/*` routes using constant-time `hmac.compare_digest`. Missing or invalid credentials receive `401 unauthorized` with `WWW-Authenticate: Bearer`.
- `GET /health` remains unauthenticated for supervisor liveness checks and exposes only non-sensitive metadata (`service`, `version`, `kind`, `host`, `backends`, `auth_required`, `ready`).
- Binding to a non-loopback address without `SWITCHBOARD_API_KEY` emits an explicit startup warning to stderr.

### Provider credential isolation

- Callers never send upstream provider API keys to the switchboard.
- `KeyStore` resolves credentials from process environment variables, optional `.env` files, or optional JSON key files, caching values in memory only.
- On an upstream `401` or `403`, `KeyStore.get(..., force=True)` reloads from environment/disk once and retries the request once.
- Missing or malformed local credentials fail closed with `503 key_unavailable` before any upstream request is issued, preventing local configuration faults from leaking diagnostic text to third-party APIs as Bearer tokens.

### Optional egress secret redaction

The switchboard exposes a duck-typed egress hook (`egress_redactor` config / `SWITCHBOARD_EGRESS_REDACTOR` env var) matching the `redact_response_obj` and `SSERedactor` API of [`egress-redactor`](https://github.com/tedinoue/ai-utilities/tree/main/egress-redactor). When configured, non-streaming JSON payloads and live SSE streams (after empty-`<think>` stripping) are scanned in-process before bytes are written to the client socket.

---

## 7. Error Taxonomy

All switchboard-generated errors return a uniform OpenAI-shaped JSON envelope:

```json
{"error": {"message": "...", "type": "<error_type>"}}
```

| HTTP Status | `error.type` | Meaning |
|---|---|---|
| `400` | `bad_request` | Malformed JSON, missing `model`, invalid `Content-Length`, or non-numeric `max_tokens` |
| `401` | `unauthorized` | Missing or invalid `Authorization: Bearer` token when `SWITCHBOARD_API_KEY` is configured |
| `404` | `not_found` | Unknown HTTP route |
| `502` | `upstream_unreachable` | Transport/connection failure contacting upstream before response headers were sent |
| `503` | `key_unavailable` | Local credential resolution failure (initial lookup or post-401/403 reload); no upstream fault |
| `503` | `model_not_served` | `vllm/<id>` not currently listed by any configured `vllm_ports` |
| `503` | `gpu_claimed` | Local request refused due to active `LOCAL_GPU_CLAIM_FILE` (includes extra `holder` field) |
| *upstream* | `upstream_error` | Upstream HTTP error passed through with status code and up to 400 bytes of upstream body |
| *(in-stream)* | `upstream_error` | Mid-stream failure emitted as a final SSE `data:` error event before socket close |

---

## 8. Known Limitations

- **No vLLM `starves` probe:** `starves` defaults to `False` for `vllm/` models because no standardized server metadata reliably distinguishes silent reasoning-budget starvation across arbitrary local engines.
- **Uncached `/v1/models` enumeration:** Listing models issues live HTTP calls to Ollama (`/api/tags`, `/api/ps`, `/api/show` per tag) and each configured `vllm_ports` entry. This is fast at typical workstation model counts and avoids stale catalogs, but high-frequency polling should be avoided.
- **Single-process threaded HTTP server:** Built on Python's `ThreadingHTTPServer` (`daemon_threads = True`, `allow_reuse_address = True`), suitable for workstation, lab, and small-team concurrency without external runtime dependencies.
