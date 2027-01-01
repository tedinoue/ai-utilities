# `gpu-crashlog`

Zero-dependency Go flight recorder for Linux GPU inference hosts. Captures 1 Hz `fsync`'d GPU, thermal, CPU, memory, Linux PSI, kernel `journald`, and inference-process telemetry to daily TSV and log files — plus a `last` subcommand that uses `/proc/stat` `btime` to reconstruct the exact final seconds before a hard lockup, kernel panic, thermal trip, or unexpected reboot.

See [WHITEPAPER.md](WHITEPAPER.md) for the full design rationale, failure model, TSV column specification, and post-reboot forensic invariants.

## Why a dedicated flight recorder?

Standard monitoring stacks (Prometheus scrape intervals of 15–60 s, buffered `journald` flushes, remote metrics shippers) routinely go dark 10–60 seconds before a GPU workstation hangs or hard-resets. `gpu-crashlog` runs as a single static binary with zero runtime dependencies, calls `fsync(2)` on every 1 Hz line, and reads local kernel interfaces directly so the last tick before the crash is already durable on disk when the machine comes back up.

## Build & test

Requires Go 1.22+ (standard library only, zero external modules):

```bash
make test       # go test -count=1 -race -v ./...
make build      # builds ./gpu-crashlog
make clean      # removes ./gpu-crashlog
```

Or run Go directly:

```bash
go test -count=1 -race -v ./...
go build -trimpath -ldflags="-s -w" -o ./gpu-crashlog .
```

## Usage

### 1. Run the 1 Hz flight recorder

```bash
./gpu-crashlog
```

Writes two daily-rotated, `fsync`-per-line streams into `CRASHLOG_DIR`:
- `vitals-YYYYMMDD.tsv` — 21-column tab-separated telemetry at 1 Hz
- `kernel-YYYYMMDD.log` — live `journalctl -k -f` kernel messages (`short-iso-precise`)

### 2. Inspect the final seconds before the current boot

After an unexpected reboot, run:

```bash
./gpu-crashlog last
# or show more lines:
./gpu-crashlog last --lines 30 --dir /var/log/gpu-crashlog
```

`gpu-crashlog last` reads `btime` from `/proc/stat`, computes the current boot timestamp, and prints the final lines from `vitals-*.tsv` and `kernel-*.log` recorded strictly before that boot.

## Configuration

Every parameter can be set via environment variables or CLI flags (flags override environment variables):

| Env var | Flag | Default | Purpose |
|---|---|---|---|
| `CRASHLOG_DIR` | `--dir` | `/var/log/gpu-crashlog` (root) or `~/.local/state/gpu-crashlog` (non-root) | Output directory for daily TSV and kernel logs |
| `CRASHLOG_TICK` | `--tick` | `1.0` | Sampling interval in seconds (minimum `0.2`) |
| `CRASHLOG_KEEP_DAYS` | `--keep-days` | `14` | Retention window in days (prunes only `vitals-*.tsv` and `kernel-*.log`) |
| `CRASHLOG_ENGINE` | `--engine` | *(empty — disabled)* | Optional HTTP metrics URL (supports Prometheus text metrics for vLLM/SGLang/llama.cpp and JSON `{running, queued}` / `{live:{slots:{active}, queue_depth}}`) |
| `CRASHLOG_PROC_NAMES` | `--proc-names` | `vllm,sglang,llama-server,ollama` | Comma-separated `/proc/<pid>/comm` prefixes for scheduler state & `wchan` tracking (set to `""` to disable) |
| `CRASHLOG_GPU_INDEX` | `--gpu-index` | *(empty — default)* | Optional `nvidia-smi -i` GPU index or UUID on multi-GPU hosts |
| `CRASHLOG_LAST_LINES` | `--lines` | `12` | Number of pre-boot lines per stream shown by `gpu-crashlog last` |

## TSV schema (`vitals-YYYYMMDD.tsv`)

| Column | Source | Description |
|---|---|---|
| `iso_time` | local wall clock | `YYYY-MM-DDTHH:MM:SS` |
| `uptime_s` | `/proc/uptime` | Seconds since boot |
| `gpu_c`, `gpu_w`, `gpu_util`, `sm_mhz`, `throttle`, `pstate` | `nvidia-smi -lms` follower | GPU temp (°C), power (W), utilization (%), SM clock (MHz), active throttle bitmask, P-state (`stale` if follower silent > 3 s) |
| `zone_max_c` | `/sys/class/thermal/thermal_zone*/temp` | Hottest Linux thermal zone (°C) |
| `cpu_busy_pct` | `/proc/stat` delta | Aggregate CPU busy percentage over the last tick |
| `mem_avail_kb`, `swap_free_kb` | `/proc/meminfo` | Available RAM and free swap (KiB) |
| `psi_mem_some10`, `psi_mem_full10`, `psi_cpu_some10`, `psi_io_full10` | `/proc/pressure/{memory,cpu,io}` | Linux PSI 10-second stall averages (%) |
| `load1` | `/proc/loadavg` | 1-minute load average |
| `eng_running`, `eng_queued` | `CRASHLOG_ENGINE` (every 5 ticks) | Active and queued inference requests (empty when disabled; `ERR` on probe failure) |
| `sched_state`, `sched_wchan` | `/proc/<pid>/{stat,wchan}` | Matched inference process state (`R`/`S`/`D`/`Z`) and kernel wait channel |

## Systemd installation

An example unit is provided in [`gpu-crashlog.service.example`](gpu-crashlog.service.example):

```bash
sudo make install
sudo cp gpu-crashlog.service.example /etc/systemd/system/gpu-crashlog.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-crashlog.service
```

The example unit sets `Nice=-10` and `OOMScoreAdjust=-900` so the flight recorder keeps flushing telemetry even during severe CPU contention or an OOM storm.

## License

MIT — see [LICENSE](../LICENSE).
