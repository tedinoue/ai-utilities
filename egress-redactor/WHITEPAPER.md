# Streaming Egress Secret Redaction for Local & Hybrid LLM Gateways

## 1. Problem & Threat Model

When running open-weight or third-party models behind a local inference router — especially when evaluating newly released checkpoints, community fine-tunes, or tool-using agents — secrets present in an agent's context window (API keys, bearer tokens, private keys, local service tokens) can be echoed out of the model via:

1. **Indirect prompt injection** instructing the model to repeat credentials into a response or exfiltrate them inside a tool call (`curl`, HTTP fetch, search query).
2. **Accidental leakage** into visible replies, chain-of-thought reasoning fields (`reasoning_content` / `thinking`), or structured tool arguments.
3. **Trojanized or modified model weights** that trigger exfiltration behavior on specific contexts.

An egress redactor sits directly on the inference router's outbound path and intercepts every byte before it reaches downstream clients, UIs, logs, or tool executors.

---

## 2. Core Design Requirements

An egress filter on the critical inference path must satisfy five invariants simultaneously:

1. **Zero catastrophic backtracking:** Every pattern must run in linear time (`O(n)`) with bounded quantifiers — never nested wildcards that could stall the router on adversarial output.
2. **Streaming-safe across arbitrary token boundaries:** LLM SSE streams emit 1–4 characters per chunk. Scanning each chunk independently misses almost every secret (`sk-p`, `roj-`, `AbCd...`).
3. **Full schema coverage:** Secrets leak through `content`, `reasoning_content` / `reasoning` / `thinking`, **and** `tool_calls[*].function.arguments` (often the highest-risk channel because a tool executor acts on it immediately).
4. **Metadata-only audit logging:** Redaction logs record `ts`, `kind`, `model`, `path`, and `field` — **never** the matched secret bytes.
5. **Low false-positive rate on developer prose:** Must not corrupt 40-char git SHAs, UUIDs, Python package names (`sk-learn`, `sk-image`), normal base64 strings, or placeholder documentation (`Bearer <token>`).

---

## 3. Detection Pipeline

Redaction runs in two ordered stages on each text buffer:

### Stage 1: Exact-match local tokens (longest-first)

Custom tokens loaded into memory from configured files (e.g. internal service bearer tokens ≥16 characters) are checked **first**, sorted longest-first so a superstring matches before a substring. Exact matches are replaced with `[REDACTED:custom_token]`. Running exact tokens ahead of generic rules ensures internal credentials are never misclassified or partially masked.

### Stage 2: High-confidence linear-time pattern rules

| Kind | Pattern | Replacement |
|---|---|---|
| `private_key` | `-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----[\s\S]{0,8192}?-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----` (plus unclosed header fallback) | `[REDACTED:private_key]` |
| `anthropic_key` | `\bsk-ant-[A-Za-z0-9_-]{20,}\b` | `[REDACTED:anthropic_key]` |
| `openai_key` | `\bsk-(?:proj-\|svcacct-\|admin-)?[A-Za-z0-9_-]{20,}\b` | `[REDACTED:openai_key]` |
| `github_token` | `\b(?:gh[pousr]_[A-Za-z0-9]{30,}\|github_pat_[A-Za-z0-9_]{30,})\b` | `[REDACTED:github_token]` |
| `google_api_key` | `\bAIza[0-9A-Za-z_-]{35}\b` | `[REDACTED:google_api_key]` |
| `aws_access_key` | `\b(?:AKIA\|ASIA)[0-9A-Z]{16}\b` | `[REDACTED:aws_access_key]` |
| `slack_token` | `\bxox[baprs]-[0-9A-Za-z-]{10,}\b` | `[REDACTED:slack_token]` |
| `fal_key` | `\bfal_sk_[A-Za-z0-9_-]{16,}:[A-Za-z0-9_-]{16,}\b` | `[REDACTED:fal_key]` |
| `jwt` | `\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b` | `[REDACTED:jwt]` |
| `bearer_token` | `(\bBearer[ \t]+)[A-Za-z0-9._~+/=-]{24,}\b` | `\1[REDACTED:bearer_token]` |

---

## 4. The Streaming SSE Holdback Algorithm

The central engineering challenge in streaming redaction is preventing **partial secret emission** before the full token has arrived, without buffering the entire response until EOF (which would destroy time-to-first-token streaming).

### Per-field sliding holdback buffer

Maintain an independent text buffer keyed by stream track:

- `("choice_field", choice_index, field_name)` for `content`, `reasoning_content`, `reasoning`
- `("tool_arg", choice_index, tool_call_index)` for streaming `tool_calls[*].function.arguments`
- `("comp_text", choice_index)` for legacy `/v1/completions` `choices[*].text`

For each incoming delta piece `p` on track `k`:

1. Append `p` to `buf[k]`.
2. Run `redact_text(buf[k])` on the entire active buffer, updating `buf[k]` with the redacted result.
3. Compare `len(buf[k])` against `H` (`DEFAULT_HOLDBACK = 160` characters — longer than standard API keys, tokens, and typical header prefixes):
   - If `len(buf[k]) <= H`: emit nothing yet for this field (keep holding).
   - If `len(buf[k]) > H`: emit `buf[k][:-H]` downstream immediately, and retain the trailing `H` characters in `buf[k]`.

### Guaranteed flush boundaries

Held tail characters must be flushed in exact order before any terminal event reaches the client:

1. **Before `finish_reason != null`:** Flush all active track buffers as properly formatted synthetic SSE `data: {...}\n\n` delta events (preserving the response `id`, `model`, and `object` template, omitting `usage`), *then* emit the chunk carrying `finish_reason`.
2. **Before `data: [DONE]`:** Flush any remaining buffered tracks before emitting `data: [DONE]\n\n`.
3. **On `finish()` / EOF:** Process any incomplete line without a trailing newline and flush all tracks so truncated streams still deliver clean redacted tails.

### Tool-call metadata preservation

In OpenAI streaming responses, the first `tool_calls` delta carries `id`, `type`, and `function.name` alongside an initial `arguments` fragment. Even when `arguments` is still held in the 160-character buffer, metadata keys (`id`, `type`, `name`) are emitted immediately so downstream clients register the tool call cleanly, while argument characters drain as the buffer fills or flushes at `finish_reason: "tool_calls"`.

---

## 5. Runtime Footprint & Integration

Because the redactor uses only the standard library and runs in-process inside the inference router:

- **Zero extra processes or GPU/NPU dependencies:** Imports directly into an existing Python HTTP proxy (`RedactingStreamWriter` wraps `wfile` in three lines).
- **Sub-millisecond overhead:** Linear-time scans over a ~160–300 character sliding window add negligible latency compared to LLM token generation.
- **Portable specification:** The holdback buffer and rule table translate cleanly to Go, Rust, or TypeScript (~250 lines) for non-Python proxies.
