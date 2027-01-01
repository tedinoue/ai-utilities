# `bench-preflight`

Pure Python 3.10+ standard-library pre-benchmark preflight gate and signed launch receipt verifier. Blocks expensive LLM evaluations and agent benchmarks from launching on unreviewed code, modified local helper modules, contended inference servers, silent truncation traps, or broken pipeline stages — with zero third-party dependencies and zero hardcoded ports, datasets, models, or hostnames.

See [CHECKLIST.md](CHECKLIST.md) for the full 8-point pre-benchmark discipline and [WHITEPAPER.md](WHITEPAPER.md) for the failure taxonomy, recursive AST import hashing algorithm, threat model, and honest limits.

## Requirements

- Python 3.10+ (standard library only; zero `pip` installs)
- `git` on `PATH` for `--reviewed-commit` and repository SHA verification

## Run tests

All unit tests run completely offline using temporary git repositories and loopback HTTP mock servers:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
```

## Quick start

### 1. Audit runner files for silent-truncation sites (`--scan-only`)

Run a read-only static scan to surface `truncat*` identifiers, length-cap variables (`max_chars`, `max_len`, `output_cap`, etc.), and head/tail slices (`[:8000]`, `[-4096:]`, `[:MAX_CHARS]`):

```bash
python3 bench_preflight.py --scan-only --runner path/to/eval_runner.py
```

### 2. Sign a launch receipt before starting a benchmark

Create a `stages.json` file recording how many times each pipeline stage ran and errored during your 2-item smoke run:

```json
{
  "worker": {"ran": 2, "errors": 0},
  "critic": {"ran": 2, "errors": 0},
  "grader": {"ran": 2, "errors": 0}
}
```

Then run `bench_preflight.py` on the execution host inside the git clone holding `--reviewed-commit`:

```bash
python3 bench_preflight.py \
  --out runs/exp01/launch_record.json \
  --runner eval/runner.py \
  --endpoint http://127.0.0.1:8000/metrics \
  --health-cmd "./scripts/check_gpu_health.sh" \
  --repo . \
  --smoke-artifact runs/exp01/smoke_2items.jsonl \
  --server-snapshot "vllm=0.8.2 model=qwen3-32b fp8 mem=64GiB/128GiB kv_headroom=48%" \
  --truncation-audit "inspected all 2 scan hits; both are log-preview only, zero model-path slicing" \
  --grader-control "pos=1/1 pass, neg=0/1 fail, nonzero_rc_zero_parsed=ERROR, hidden_tests_isolated=yes" \
  --design "rev=a1b2c3d arm_baseline vs arm_patch primary=resolved_rate repeat_arm=included" \
  --reader-schedule "cron raw-trace check armed at +5m/+10m/+15m then every 15m" \
  --code-author "alice" \
  --reviewer "bob" \
  --reviewed-commit a1b2c3d \
  --review-record "PR #42: 2 findings (retry backoff, exit-code check), both fixed in a1b2c3d" \
  --stage-counts runs/exp01/smoke_stage_counts.json \
  --signed-by "bob"
```

What happens on sign:
- Parses every `--runner` Python file with `ast` and recursively discovers all same-directory `.py` imports.
- Verifies `--reviewed-commit` is a real commit SHA (rejects moving refs like `HEAD`, branch names, and hex-looking branch names) and checks every discovered file byte-for-byte against `git show <full_sha>:./<filename>`.
- Records `runner_sha256` for every discovered file and prints/records any non-stdlib, non-local imports in `unchecked_imports`.
- Rejects `reviewer == author` (case-insensitive).
- Verifies every stage in `--stage-counts` has whole-number `ran >= 1` and `errors == 0`.
- Probes `--endpoint` (JSON metrics or Prometheus text exposition) and fails closed if any active/running/waiting/queued counter is `> 0` (or `watcher_held` is `false`), unless `--allow-busy` is explicitly passed.
- Runs `--health-cmd` and fails closed on non-zero exit code.
- Atomically writes `launch_record.json` via temporary file + `os.replace`.

### 3. Gate launcher startup (`--verify`)

Add one fail-closed line at the top of your benchmark launcher script:

```bash
python3 bench_preflight.py --verify runs/exp01/launch_record.json --max-age-hours 12 || exit 1
```

Or in Python:

```python
import sys
from bench_preflight import verify_receipt

ok, errors = verify_receipt("runs/exp01/launch_record.json", max_age_hours=12.0)
if not ok:
    for err in errors:
        print(f"PREFLIGHT BLOCKED: {err}", file=sys.stderr)
    sys.exit(1)
```

`--verify` checks:
- Schema version (`>= 2`) and presence of all required non-empty fields
- Timestamp freshness (`<= --max-age-hours`, rejecting future clock skew `> 15m`; pass `--max-age-hours 0` to disable expiry)
- On-disk existence of every listed `--smoke-artifact`
- On-disk SHA-256 of every file in `runner_sha256` (catches any post-signing edit to the runner or any recursively imported local helper module)
- `code_review` completeness and `reviewer != author`
- `stage_counts` validity (`ran >= 1`, `errors == 0`)
- Recorded `endpoint_probe` idle/OK state and `health_check` pass state

## Exit code contract

| Mode | Exit `0` | Exit `1` | Exit `2` |
|---|---|---|---|
| Sign (`--out ...`) | Receipt written atomically | Any preflight check failed (no receipt written) | Invalid CLI arguments (`argparse`) |
| Verify (`--verify ...`) | Receipt valid, fresh, and untampered | Receipt missing, stale, malformed, or tampered | Invalid CLI arguments (`argparse`) |
| Scan (`--scan-only ...`) | Scan completed (hits printed; 0 or more) | Runner file not found | `--runner` omitted or invalid CLI arguments |

## License

MIT — see [LICENSE](../LICENSE).
