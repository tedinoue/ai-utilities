# Pre-Benchmark Preflight & Signed Launch Receipt Architecture

## 1. Problem & Failure Taxonomy

Multi-hour LLM evaluations and agent benchmarks (SWE-bench, tool-use suites, multi-stage critique/repair pipelines, local quantized weight comparisons) rarely fail loudly at second zero. Instead, they fail **silently**, burning hours of GPU time or API spend to produce a clean-looking headline number that is scientifically invalid.

In practice, invalidated runs cluster into six recurring failure modes:

1. **Contended or misconfigured inference servers:** Background cron jobs, stray agent workers, or leftover eval processes share GPU KV-cache with the benchmark, distorting latency, triggering cache evictions, or hitting server-side token clamps.
2. **Unreviewed last-minute edits in helper modules:** A reviewer approves `runner.py` at commit `A`, the author makes a "tiny fix" to `helper_utils.py` (imported by `runner.py`) without committing or re-reviewing, and the benchmark runs unreviewed code while citing commit `A`.
3. **Silent output truncation on the model path:** A seemingly harmless `stdout[:8000]` or `stderr[-4096:]` clips stack traces, compiler errors, or failing assertions before the model sees them. The model appears weak, when in fact the harness mutilated its evidence.
4. **Dead or silently erroring pipeline stages:** A multi-stage pipeline (`worker` → `critic` → `repair`) catches exceptions in the `critic` stage and falls back to the uncritiqued draft. The run completes with 100% item coverage while an entire architectural component errored on every single call.
5. **Broken or leaky graders:** A test harness exits non-zero on a syntax error with zero parsed test failures and gets scored as a pass, or the evaluated code executes beside hidden tests and prints/copies them.
6. **Post-mortem discovery of mid-run regressions:** Nobody reads raw model traces until 6 hours later, when 300 items have already been burned under a broken prompt template or grammar failure.

`bench-preflight` addresses these failure modes with a **deterministic, fail-closed launch gate** that converts a pre-benchmark checklist (see [CHECKLIST.md](CHECKLIST.md)) into verifiable, machine-checked invariants stored in a time-bounded JSON launch receipt.

---

## 2. Core Design Principles

1. **Deterministic plumbing only — never prose judgment:** `bench_preflight.py` checks file existence, SHA-256 digests, git blob equality, AST imports, numeric active-request counters, process exit codes, timestamps, and JSON schemas. It does **not** use heuristics or another LLM to decide whether a truncation slice is "probably fine" or whether a review comment is "good enough."
2. **Benchmark- and stack-agnostic:** Zero hardcoded ports, hostnames, model names, datasets, or inference engines. Works identically against vLLM, llama.cpp, Ollama, SGLang, custom HTTP routers, or cloud-only harnesses.
3. **Fail-closed at both sign time and launch time:** Signing refuses to write a receipt if any mechanical check fails. Launchers call `--verify <launch_record.json>` as a 1-line startup gate that re-checks freshness, schema completeness, and on-disk file hashes before the first benchmark item runs.
4. **Zero third-party dependencies:** Pure Python 3.10+ standard library plus `git`, so the gate adds zero supply-chain surface and runs anywhere the harness runs.

---

## 3. Code Provenance: Recursive AST Import Hashing vs. Reviewed Git Commit

A common loophole in benchmark provenance is recording only `git rev-parse HEAD` (which ignores dirty working-tree files) or hashing only the entrypoint script (which misses edits inside sibling helper modules).

`bench_preflight.py` closes both loopholes through a two-phase provenance check:

### Phase 1: Recursive same-directory AST import discovery (`with_local_imports`)

Starting from every `--runner` path:
1. Resolve the absolute path and add it to the `seen` set.
2. For `.py` files, parse the source with Python's `ast.parse` and walk every `ast.Import` and `ast.ImportFrom` node.
3. For each imported top-level module name `m`:
   - If `<file.parent>/<m>.py` exists on disk, enqueue it recursively so transitive local helpers (`runner.py` → `helper_mod.py` → `deep_mod.py`) are all included in the reviewed set.
   - Otherwise, if `m` is not in `sys.stdlib_module_names`, record the full import name in `unchecked_imports`.

### Phase 2: Immutable commit SHA & byte-for-byte blob comparison (`check_reviewed_commit`)

1. Reject `--reviewed-commit` unless it matches `^[0-9a-fA-F]{7,40}$` — blocking moving symbolic refs such as `HEAD`, `@`, `:0`, or branch names (`main`).
2. Resolve the full 40-character commit SHA via `git rev-parse --verify --quiet <commit>^{commit}`.
3. Verify `full_sha.startswith(commit.lower())`. This specifically catches **hex-named branches or tags** (e.g., a branch literally named `cafe1234` pointing to a different commit SHA).
4. For every file `f` in the recursively discovered set, extract the exact committed bytes via `git show <full_sha>:./<f.name>` and assert `blob.stdout == f.read_bytes()`.
5. Record the full 40-character SHA under `code_review.commit`, the SHA-256 of every verified file under `runner_sha256`, and any non-local, non-stdlib imports under `unchecked_imports`.

When `--verify` later runs at launcher startup, it recomputes the SHA-256 of every path in `runner_sha256` directly from disk. Any post-signing edit to either the entrypoint or a transitive local helper immediately fails verification with exit code `1`.

---

## 4. Separation of Duties & Stage Execution Proof

### Independent code review (`reviewer != author`)

Self-review misses the exact blind spots that created a harness bug. Both signing and `--verify` enforce:

```python
reviewer.strip().lower() != author.strip().lower()
```

and require non-empty `author`, `reviewer`, `commit`, and `record` fields inside `code_review`.

### Per-stage smoke counts (`stage_counts`)

To prevent multi-stage pipelines from launching while an entire stage is dead or silently catching errors, `--stage-counts` takes a JSON object mapping every design stage to whole-number execution counts from the smoke run:

```json
{
  "worker": {"ran": 2, "errors": 0},
  "critic": {"ran": 2, "errors": 0}
}
```

Validation enforces:
- Non-empty JSON object
- Strict integer type check (`type(val) is int`, explicitly rejecting `bool` since `isinstance(True, int)` is `True` in Python)
- Non-negative counts, with `ran >= 1` and `errors == 0` for every listed stage

---

## 5. Static Silent-Truncation Audit

Silent truncation is one of the most destructive and hardest-to-spot bugs in agent benchmarks. `scan_truncation` scans non-comment lines across the runner and its local imports against four deterministic regex classes:

| Pattern kind | Regex | Catches |
|---|---|---|
| `truncate_ident` | `\btruncat\w*\b` (case-insensitive) | `truncate_output(...)`, `truncated = True` |
| `max_chars_or_len` | `\b(?:max_chars\|max_len\|max_output\|char_limit\|clip_len\|output_cap)\b` (case-insensitive) | Common length-cap configuration variables |
| `head_slice` | `\[\s*:\s*(?:\d{2,}\|[A-Z][A-Z0-9_]{2,})\s*\]` | `out[:8000]`, `text[:MAX_LEN]` (ignores tiny 1-digit slices like `out[:3]`) |
| `tail_slice` | `\[\s*-\s*(?:\d{2,}\|[A-Z][A-Z0-9_]{2,})\s*:\s*\]` | `stderr[-4096:]`, `log[-TAIL_CAP:]` |

Comments (`# ...`) are skipped to avoid false alarms on explanatory notes.

Crucially, **the scanner does not auto-fail or auto-pass hits**. Some slices belong exclusively to terminal display previews or logging rather than model inputs. Instead:
1. Every hit (`file`, `line`, `kinds`, `text`) is embedded verbatim into `truncation_scan_hits` inside the receipt and echoed on sign output.
2. The signer must inspect every hit and supply an explicit `--truncation-audit` verdict on the record.
3. `--scan-only` exposes the scanner standalone for early development and CI checks.

---

## 6. Live Server Idle & Host Health Verification

When `--endpoint <url>` is supplied, `probe_endpoint` performs a live HTTP `GET` (5-second timeout) and parses the response in one of two formats:

1. **JSON telemetry (nested or flat):** Recursively walks dicts and lists to collect numeric (non-boolean) values whose key matches common concurrency counters: `active`, `running`, `num_running`, `num_requests_running`, `queue_depth`, `queued`, `waiting`, `num_waiting`, `num_requests_waiting`, `in_flight`, `inflight`. Also checks an optional top-level boolean `watcher_held` field (if explicitly `false`, background watchers are active).
2. **Prometheus text exposition (vLLM, SGLang, TGI, etc.):** Matches metric lines (`metric_name{labels} value`) whose metric name contains `running`, `waiting`, `queued`, `queue_depth`, `in_flight`, or `active_requests`.

Any counter `> 0` is placed into `busy`. Signing and `--verify` both fail closed if:
- The HTTP probe fails (transport error, timeout, or non-2xx status),
- `busy` is non-empty without `--allow-busy`, or
- `watcher_held` is explicitly `false` without `--allow-busy`.

Passing `--allow-busy` is permitted for intentional shared-load experiments, and `"allow_busy": true` is permanently recorded in the receipt so downstream readers know the measurement was not taken on an idle host.

For host-level checks that do not expose an HTTP endpoint (GPU temperature, ECC errors, disk space, container hygiene), `--health-cmd "<cmd>"` runs a caller-supplied command with a 30-second timeout, records `returncode`, `stdout`, and `stderr`, and fails closed on any non-zero exit code.

---

## 7. Signed Time-Bounded Launch Receipt & Tamper Detection

### Schema (`schema_version = 2`)

Receipts are written atomically (`<out>.tmp` + `os.replace`) so a crash never leaves a half-written JSON file. Required top-level fields:

| Field | Purpose |
|---|---|
| `schema_version` | Integer `>= 2` (rejects older receipts missing code review / hashes) |
| `created_at_utc` | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) |
| `signed_by` | Responsible human lead or reviewer signing the launch |
| `repo` | Target repository path, `git_sha`, and `dirty_count` |
| `server_snapshot` | Live engine/model/memory/headroom snapshot (explicit or derived from probe/health check) |
| `smoke_artifacts` | Resolved paths to real smoke output files (verified to exist at both sign and verify time) |
| `truncation_scan_hits` & `truncation_audit` | Machine-generated scan hits + explicit human inspection verdict |
| `grader_control` | Positive/negative control and test-isolation summary |
| `design` | Pre-registered revision, arm contrast, and primary outcome |
| `reader_schedule` | Live transcript monitoring schedule armed before launch |
| `code_review` | `{author, reviewer, commit, record}` |
| `stage_counts` | `{stage: {ran, errors}}` |
| `runner_sha256` | `{absolute_path: sha256_hex}` for every runner and recursively imported local module |
| `unchecked_imports` | Non-stdlib, non-local imports not covered by commit/hash verification |

### Verification invariants (`--verify`)

`verify_receipt(path, max_age_hours=12.0)` enforces:
1. Receipt file exists and parses as a JSON object.
2. `schema_version` is an `int` (not `bool`, not `str`) and `>= 2`.
3. Every required field is present and non-empty.
4. `created_at_utc` is valid ISO-8601, not more than 15 minutes in the future (clock-skew guard), and within `max_age_hours` (unless `max_age_hours <= 0`).
5. Every listed smoke artifact exists on disk.
6. Every file in `runner_sha256` exists on disk and its live SHA-256 digest matches the receipt byte-for-byte.
7. `code_review` has all four fields and `reviewer != author`.
8. `stage_counts` passes `ran >= 1` and `errors == 0` for all stages.
9. If `endpoint_probe` is present, `ok` is true, and neither `busy` nor `watcher_held == False` occurred unless `allow_busy` is true.
10. If `health_check` is present, `ok` is true.

---

## 8. Threat Model & Honest Limits

`bench-preflight` is designed as a **discipline and provenance guardrail** against accidental invalidation, stale code, and rushed launches — not a cryptographic security boundary against a malicious insider with write access to the launch host.

Explicit boundaries to keep in mind:
- **Omitted stages & swallowed errors:** The signer supplies `--stage-counts`. The script cannot know if a stage was omitted from the JSON file or if the runner caught an exception without incrementing its error counter.
- **External packages & non-local directories:** Only same-directory `.py` modules imported by `--runner` are recursively compared against `--reviewed-commit` and hashed. Installed site-packages or modules loaded from other directories via `sys.path` are surfaced transparently in `unchecked_imports` rather than silently ignored.
- **Dynamic imports:** `importlib.import_module(...)`, `__import__(...)`, or `exec(...)` are not visible to static AST traversal.
- **Editable JSON receipt:** Anyone with filesystem write permission can manually edit `launch_record.json` (though they cannot forge a mismatch between `runner_sha256` and disk without also altering the receipt, and `code_review.commit` remains auditable against git history). Environments requiring non-repudiation can wrap `launch_record.json` with a detached GPG/Sigstore signature or commit it to an append-only log.
- **Point-in-time server probe:** `--endpoint` proves the inference server was idle at sign time; continuous runtime integrity relies on the armed live transcript reader (`--reader-schedule`) and server-side logging.
