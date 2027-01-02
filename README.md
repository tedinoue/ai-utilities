# AI Utilities

A collection of small, standalone, zero-dependency utilities built for running local and hybrid AI agent infrastructure reliably.

Rather than scattering dozens of tiny single-purpose repositories across GitHub, each utility lives in its own self-contained subfolder with:

- **Working code & unit tests** (zero third-party runtime dependencies by design)
- **`README.md`** — quick-start usage, build instructions, and integration examples
- **`WHITEPAPER.md`** — a complete architectural specification (threat model, algorithms, edge cases, and design rationale) so you can drop the code in directly **or** recreate the exact behavior in any language or stack

## Index

### Security, Boundary Hygiene & Agent Guards

| Utility | Language | What it does | Docs |
|---|---|---|---|
| [`ingress-sanitize/`](ingress-sanitize/) | Go (stdlib) + Python bridge | Strips invisible Unicode prompt-injection steganography (Tags, Variation Selectors Supplement, BiDi overrides, zero-width controls) and hidden HTML/CSS elements from untrusted text before it enters an LLM context. Runs as a CLI, JSON filter, or loopback HTTP daemon. | [README](ingress-sanitize/README.md) · [Whitepaper](ingress-sanitize/WHITEPAPER.md) |
| [`egress-redactor/`](egress-redactor/) | Python (stdlib) | Redacts high-confidence secrets (API keys, private keys, JWTs, bearer tokens, and custom local tokens) from non-streaming JSON and live OpenAI/Anthropic SSE streams — including secrets split across arbitrary chunk boundaries, reasoning traces, and tool-call arguments. | [README](egress-redactor/README.md) · [Whitepaper](egress-redactor/WHITEPAPER.md) |
| [`garble-guard/`](garble-guard/) | Python (stdlib) | Bounded-memory streaming detector for degenerate local-LLM token loops and `U+FFFD` replacement floods (`Stream.feed()` + CLI), separating real gibberish from repetitive code, JSON, SQL, and non-Latin prose. | [README](garble-guard/README.md) · [Whitepaper](garble-guard/WHITEPAPER.md) |
| [`agent-shell-guards/`](agent-shell-guards/) | Python (stdlib) | Deterministic `PreToolUse` shell, SSH, Git, and protected-file guard kit (`bash_quoting_guard`, `ssh_payload_guard`, `git_destructive_guard`, `protected_file_guard`) plus `saferun` post-shell-parse `@file` argument launcher. | [README](agent-shell-guards/README.md) · [Whitepaper](agent-shell-guards/WHITEPAPER.md) |
| [`git-safe-commit/`](git-safe-commit/) | Bash + `git` | Multi-agent shared-clone commit/push wrapper: pathspec-scoped staging, `-F` prose safety, cross-platform atomic mutex with stale recovery, `.git/index.lock` retry, and dirty-tree temporary-worktree push fallback. | [README](git-safe-commit/README.md) · [Whitepaper](git-safe-commit/WHITEPAPER.md) |
| [`safe-db-copy/`](safe-db-copy/) | Python (stdlib) | `flock`-serialized SQLite WAL online backup helper with pre-copy free-space floor, max-scratch cap, and TTL expiry sweeping (including `-wal`/`-shm`/`-journal` sidecars) so agents and tests never fill a disk. | [README](safe-db-copy/README.md) · [Whitepaper](safe-db-copy/WHITEPAPER.md) |

### Agent Memory, Context & Continuity (MCP Servers)

| Utility | Language | What it does | Docs |
|---|---|---|---|
| [`smart-memory/`](smart-memory/) | Python (`mcp`; optional `fastembed`/`numpy`) | **SMART** (Synthetic Memory Activation and Retrieval Threading): local-first SQLite + FTS5 linked, nonsense-probe calibrated episodic and procedural memory MCP server with surprise-weighted MMR, directed `why`-annotated links, non-destructive supersession, and strict `_CheckedArgs` tool validation. | [README](smart-memory/README.md) · [Whitepaper](smart-memory/WHITEPAPER.md) |
| [`ctx-fts-mcp/`](ctx-fts-mcp/) | Go (stdlib + CGo `libsqlite3`) + Python (stdlib) | Zero-dependency SQLite FTS5/BM25 context offloader and MCP server (`ctx_run`, `ctx_index_file`, `ctx_search`) that indexes large command outputs and files into heading-aware chunks with process-group timeout isolation so verbose tool output never floods an agent's context window. | [README](ctx-fts-mcp/README.md) · [Whitepaper](ctx-fts-mcp/WHITEPAPER.md) |
| [`book-bible-server/`](book-bible-server/) | Python (`mcp` + stdlib SQLite/FTS5) | Local-first multi-project continuity bible MCP server for long-form fiction and worldbuilding: entity-attribute-relationship graph, chapter-indexed provenance, timeline/thread tracking, and append-only `change_log`. | [README](book-bible-server/README.md) · [Whitepaper](book-bible-server/WHITEPAPER.md) |

### Local Inference, GPU Ops & Media

| Utility | Language | What it does | Docs |
|---|---|---|---|
| [`llm-switchboard/`](llm-switchboard/) | Python (stdlib) | Zero-dependency hybrid local (Ollama/vLLM/llama.cpp) + cloud OpenAI-compatible switchboard with structural local/cloud GPU-claim isolation, served-not-card context introspection, reasoning `max_tokens` floor, empty-`<think>` SSE filter, and Ollama graded reasoning + tool-call bridge. | [README](llm-switchboard/README.md) · [Whitepaper](llm-switchboard/WHITEPAPER.md) |
| [`gpu-crashlog/`](gpu-crashlog/) | Go (stdlib) | 1 Hz `fsync`'d Linux GPU (`nvidia-smi`), thermal zone, Linux PSI, scheduler `wchan`, and `journalctl -k` blackbox flight recorder with post-reboot `/proc/stat` `btime` forensics (`gpu-crashlog last`). | [README](gpu-crashlog/README.md) · [Whitepaper](gpu-crashlog/WHITEPAPER.md) |
| [`spark-music-studio/`](spark-music-studio/) | Go (stdlib) + optional Python | Lightweight local web studio for ACE Music v1 Flash (auto-enables `../ace-turbo/` and `../parakeet-turbo/` if built) and optional lower-VRAM `--engine groova` (`../groova-dit-fp8/`): single static Go binary with embedded 3-pane UI, 30m resident warm worker with idle auto-unload, melody-preserving ABC-score remixing, 600× RT Parakeet-Turbo / WhisperX global-DP lyric sync with 10s outro fade cap, and 720p 3D waveform MP4 export with closed captions. | [README](spark-music-studio/README.md) · [Whitepaper](spark-music-studio/WHITEPAPER.md) |
| [`parakeet-turbo/`](parakeet-turbo/) | CUDA C++17 (`cuBLAS` + `cuFFT`) | Zero-Python, zero-NeMo **1.4 MB** native C++/CUDA engine for NVIDIA Parakeet-TDT-0.6B-v3 (`sm_80+`): 32 MB double-buffered pinned streaming weight loader (**0.40 s** cold start vs ~14.8 s NeMo), GPU STFT/Slaney mel (`cos=1.000000`), export-folded BatchNorm + BF16 Tensor Core FastConformer with zero-copy fused `rel_shift`, and per-row INT8 vectorized `joint.out` TDT decoder (**550–700× real-time** warm, `cos=0.9996`, word-level JSON + `--serve` daemon). | [README](parakeet-turbo/README.md) |
| [`ace-turbo/`](ace-turbo/) | CUDA C++17 + Python (`torch`/`ctypes`) | Portable `sm_89+` (Ada/Hopper/Blackwell) zero-patch accelerator for ACE Music v1 Flash: native 128-bit W4A16 LM GEMV (`cos=1.000000`), native `causal_conv1d_k4` (`cos=0.999996`), fused row-wise × channel-wise FP8 E4M3 SwiGLU MLPs (`mlp_only`, `cos=0.987360`, `1.31×` DiT speedup, `-1.7 GiB` VRAM), and single-GPU `ACEMUSIC_LOW_VRAM=1` anti-thrash setup (**~2× real time** warm on GB10). | [README](ace-turbo/README.md) · [Whitepaper](ace-turbo/WHITEPAPER.md) |
| [`groova-dit-fp8/`](groova-dit-fp8/) | CUDA C++17 + Python (`torch`/`ctypes`) | Drop-in FP8 E4M3 + 16-layer CUDA Graph FlowHead DiT engine for GroovaMusic (`sm_89`/`90`/`120`/`121`, 3.4× end-to-end speedup, `0.999668` cosine vs BF16, ~6.3 GiB loaded / ~7.5–8.0 GiB peak VRAM). *(MIT engine; upstream weights are non-commercial.)* | [README](groova-dit-fp8/README.md) · [Whitepaper](groova-dit-fp8/WHITEPAPER.md) |

### Research, Evaluation & Home Automation

| Utility | Language | What it does | Docs |
|---|---|---|---|
| [`bench-preflight/`](bench-preflight/) | Python (stdlib) | Signed launch-receipt gate for expensive LLM evaluations: recursively hashes AST-imported local modules against a reviewed git commit SHA, enforces `reviewer != author`, statically scans for silent truncations, and verifies live server idle counts before launch. | [README](bench-preflight/README.md) · [Whitepaper](bench-preflight/WHITEPAPER.md) |
| [`paper-verify/`](paper-verify/) | Python (stdlib) | Zero-dependency scholarly paper metadata fetcher (Crossref, PubMed, PMC, bioRxiv/medRxiv, arXiv, Semantic Scholar, Open Library) and strict 3-way citation verifier (`confirmed` / `mismatch` / `could_not_verify`) that never conflates rate limits or transport errors with hallucinated IDs. | [README](paper-verify/README.md) · [Whitepaper](paper-verify/WHITEPAPER.md) |
| [`ulmo-research-librarian/`](ulmo-research-librarian/) | Architecture Whitepaper + Prompts + Python (stdlib) | Architecture whitepaper, sanitized drop-in system prompt, OpenAI-compatible tool schemas, and standalone deterministic `quote_check.py` verifier for running a grounded, local-model research librarian on desktop hardware. | [README](ulmo-research-librarian/README.md) · [Whitepaper](ulmo-research-librarian/WHITEPAPER.md) |
| [`local-home-clis/`](local-home-clis/) | Python (stdlib) | Zero-dependency local/keyless smart-home CLIs for API rug-pulls and agent tooling: keyless Auth0 `ecobee`, SolarEdge V2 OAuth2 with rotating-token locks & credit budget, local XML/gzip `ted5000`, `eisy`/IoX with off-limits write guards, and local TCP autokey-XOR `kasa` firmware scheduling. | [README](local-home-clis/README.md) · [Whitepaper](local-home-clis/WHITEPAPER.md) |

## Design principles

1. **Zero third-party runtime dependencies.** Every utility compiles or runs with the language's standard library alone, so it builds offline, starts in milliseconds, and carries no supply-chain bloat.
2. **Deterministic structure at the boundary.** Boundary hygiene checks operate on codepoint ranges, markup structure, and linear-time patterns — never by asking another LLM to judge untrusted prose.
3. **Architecture-first documentation.** Every subfolder ships a standalone `WHITEPAPER.md` describing the exact data flow, invariants, and failure boundaries so the design outlives any single runtime.

## License

MIT — see [LICENSE](LICENSE).
