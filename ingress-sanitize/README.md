# `ingress-sanitize`

Zero-dependency Go binary (plus an optional thin Python bridge) that strips invisible Unicode prompt-injection steganography and hidden HTML/CSS blocks from untrusted external text before it enters an LLM context.

See [WHITEPAPER.md](WHITEPAPER.md) for the complete threat model, exact codepoint ranges, threshold design, and language-agnostic implementation guide.

## Build & test

```bash
bash build.sh                    # runs `go test -race -v ./...` and installs to ~/.local/bin/ingress-sanitize
# or build locally:
go test -race -v ./...
go build -trimpath -o ./ingress-sanitize .
```

## Usage

### 1. Pipe plain text or HTML through stdin

```bash
curl -s https://example.com | ingress-sanitize --html --source "https://example.com"
```

### 2. Structured JSON output

```bash
echo "untrusted text" | ingress-sanitize --json --source "fetch"
```

Returns:
```json
{
  "text": "untrusted text",
  "flagged": false,
  "total_stripped": 0,
  "counts": {
    "unicode_tags": 0,
    "variation_selectors": 0,
    "zero_width": 0,
    "bidi_controls": 0,
    "hidden_html": 0
  },
  "source": "fetch"
}
```

### 3. Loopback HTTP daemon

```bash
ingress-sanitize --serve 127.0.0.1:8397
```

- `GET /health` — JSON counters (`requests`, `flagged`, `total_stripped`, `last_flagged_at`)
- `POST /sanitize` — JSON body `{"text": "...", "html": true, "source": "...", "prepend_banner": true}`

### 4. Python bridge

```python
from untrusted_sanitize import sanitize, sanitize_text

clean = sanitize_text(raw_html, html=True, source="https://example.com")
```

Resolution order: `INGRESS_SANITIZE_URL` (HTTP daemon) → `INGRESS_SANITIZE_BIN` (`~/.local/bin/ingress-sanitize`) → built-in pure-Python fallback.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `INGRESS_SANITIZE_LOG` | `~/.cache/ingress_sanitizer.jsonl` | Append-only JSONL audit log for flagged inputs (metadata only, never payloads) |
| `INGRESS_SANITIZE_BIN` | `~/.local/bin/ingress-sanitize` | Binary path used by `untrusted_sanitize.py` |
| `INGRESS_SANITIZE_URL` | *(unset)* | Optional loopback daemon URL for `untrusted_sanitize.py` |
