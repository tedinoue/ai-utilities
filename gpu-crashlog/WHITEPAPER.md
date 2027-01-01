# GPU Crashlog: A 1 Hz `fsync`'d Flight Recorder & Post-Reboot Forensic Architecture for Linux GPU Hosts

## 1. Problem Statement & Failure Model

High-power Linux GPU hosts running local LLM inference, training, or media generation fail in ways that defeat ordinary observability tools:

1. **Scrape-interval blindness:** Prometheus exporters and dashboards typically scrape every 15–60 seconds. A thermal runaway, GPU memory-pressure cascade, PCIe link drop (`NVRM: Xid 79`), or unified-memory OOM thrash can transition from healthy to dead in 3–8 seconds — leaving zero samples from the fatal interval.
2. **Page-cache loss on hard reset:** Buffered loggers (stdio, Python `logging`, or `systemd-journald` default sync intervals) hold the most recent kilobytes in volatile RAM. When a kernel panic, hardware watchdog reset, or PSU brownout cuts power, the final seconds of evidence vanish with the page cache.
3. **Subprocess-spawn stalls under failure:** A naive shell script that forks `nvidia-smi` once per second stalls or blocks in uninterruptible sleep (`D` state) as soon as NVML, the GPU driver, or memory allocation wedges — losing *host* telemetry (PSI, memory, CPU, thermal zones) at the exact moment GPU telemetry freezes.
4. **Post-reboot log-hunting friction:** After a reboot, operators must correlate wall-clock boot time against rotated metrics and `journalctl -b -1` (which is often truncated or absent on hard resets).

`gpu-crashlog` addresses all four failure modes with a single zero-dependency Go binary designed as an aircraft-style **black-box flight recorder**: tiny footprint, isolated blocking followers, explicit staleness reporting, `fsync(2)` per line, and deterministic post-reboot reconstruction anchored to `/proc/stat` `btime`.

---

## 2. Architectural Overview

```
                    ┌─────────────────────────────────────────┐
                    │         gpu-crashlog (1 Hz loop)        │
                    │  Nice=-10 · OOMScoreAdjust=-900         │
                    └───────┬──────────────────┬──────────────┘
                            │                  │
        ┌───────────────────▼───┐          ┌───▼────────────────────────┐
        │ Async GPU Follower    │          │ Direct /proc & /sys Reads  │
        │ nvidia-smi -lms 1000  │          │  /proc/stat (CPU + btime)  │
        │ (mutex + timestamp)   │          │  /proc/meminfo             │
        └───────────────────────┘          │  /proc/pressure/* (PSI)    │
                                           │  /proc/uptime, /loadavg    │
        ┌───────────────────────┐          │  /sys/class/thermal/*      │
        │ Async Kernel Follower │          │  /proc/<pid>/{comm,stat,   │
        │ journalctl -k -f      │          │               wchan}       │
        └───────────┬───────────┘          └───┬────────────────────────┘
                    │                          │  (optional, every 5 ticks)
                    │                          ├──► HTTP /metrics probe
                    ▼                          ▼
        kernel-YYYYMMDD.log          vitals-YYYYMMDD.tsv
        (append + fsync/line)        (append + fsync/line)
```

### Core Design Decisions

#### 2.1 One `fsync(2)` per line
Every `vitals-YYYYMMDD.tsv` row (~130 bytes) and every `kernel-YYYYMMDD.log` line is written with `O_WRONLY|O_APPEND|O_CREATE` and immediately followed by `file.Sync()`. At 1 Hz, one `fsync` per second costs negligible I/O bandwidth on any NVMe or SSD while bounding data loss on sudden power loss or kernel panic to at most one in-flight tick (< 1 second).

#### 2.2 Decoupled streaming `nvidia-smi` follower with explicit staleness
Instead of spawning `nvidia-smi` synchronously inside the 1 Hz tick loop, a background goroutine maintains a single long-lived `nvidia-smi --query-gpu=... --format=csv,noheader,nounits -lms <ms>` child process. Each parsed CSV line updates a mutex-protected snapshot stamped with `time.Now()`.

On every tick, the main loop reads the snapshot without blocking. If no GPU sample has arrived within `max(3s, 3 * tick)`, all six GPU columns record the literal sentinel `stale`. This yields two guarantees:
- **No head-of-line blocking:** If the NVIDIA driver or NVML locks up, the flight recorder continues logging CPU, memory, PSI, thermal zones, and process `wchan` every second.
- **Driver hang becomes a first-class signal:** A transition from numeric GPU telemetry to `stale` marks the exact second the GPU driver stopped responding — often several seconds before a full kernel hang or reboot.

#### 2.3 Linux PSI (`some` / `full`) over load average alone
Load average (`load1`) lags sudden pressure spikes and mixes runnable CPU tasks with uninterruptible I/O waits. `gpu-crashlog` reads Linux Pressure Stall Information (`/proc/pressure/{memory,cpu,io}`) `avg10` percentages alongside `MemAvailable` and `SwapFree`:
- `psi_mem_some10` / `psi_mem_full10`: distinguishes benign cache pressure from catastrophic page-reclaim thrashing (`full > 0` means *all* non-idle tasks are stalled waiting on memory).
- `psi_cpu_some10`: detects scheduler starvation before watchdog soft lockups.
- `psi_io_full10`: detects disk/swap saturation that could stall model loading or paging.

#### 2.4 Thermal-zone ceiling alongside GPU die temperature
GPU die temperature (`temperature.gpu`) does not capture CPU package, VRM, NVMe, SoC, or chassis thermal trips. Scanning all `/sys/class/thermal/thermal_zone*/temp` nodes (millidegrees Celsius) and recording the maximum (`zone_max_c`) captures non-GPU thermal trips in a single scalar column without hardcoding board-specific zone indices.

#### 2.5 Inference-process state & `wchan` tracking
Inference engines often wedge silently inside a kernel driver call before any HTTP timeout fires. `gpu-crashlog` scans `/proc/<pid>/comm` every 60 seconds (or immediately when the tracked PID disappears) for configurable process name prefixes (default: `vllm,sglang,llama-server,ollama`):
- **15-byte kernel `comm` prefix matching:** Linux truncates `/proc/<pid>/comm` to `TASK_COMM_LEN - 1` (15 bytes), so longer thread/process names such as `sglang::scheduler` appear as `sglang::schedul`. Prefix matching handles kernel truncation without brittle exact strings.
- **Safe `/proc/<pid>/stat` parsing:** The parser locates the **last** `)` character in `/proc/<pid>/stat` before extracting the state field (`R`, `S`, `D`, `Z`, `T`), preventing misparsing when process names contain spaces or nested parentheses.
- **Kernel wait channel (`wchan`):** Reading `/proc/<pid>/wchan` (normalizing `"0"` to empty) reveals *where* a `D`-state process is stuck in the kernel (e.g. a DRM fence wait, page reclaim, or PCIe reset).

#### 2.6 Optional, non-blocking inference metrics probe
When `CRASHLOG_ENGINE` is empty (the default), no HTTP calls are issued and `eng_running`/`eng_queued` remain empty. When configured, the recorder probes the endpoint every 5 ticks with a hard 500 ms HTTP timeout and 256 KiB response cap, parsing either Prometheus text exposition (`vllm:num_requests_running`/`waiting`, `sglang:num_running_reqs`/`queue_reqs`, `llamacpp:requests_processing`/`deferred`) or JSON objects (`{running, queued}` / `{live:{slots:{active}, queue_depth}}`). Any transport error, non-200 status, or unrecognized payload records `ERR` without blocking the tick loop beyond 500 ms.

#### 2.7 Independent kernel `journald` follower
A second goroutine runs `journalctl -k -f -n 0 -o short-iso-precise --no-pager` and appends every kernel log line (`NVRM: Xid`, PCIe AER errors, OOM killer invocations, MCEs, soft lockup traces) to `kernel-YYYYMMDD.log` with per-line `fsync(2)`. Even if `journald` itself has not flushed its binary journal before a sudden reset, any line delivered to the pipe before the crash is already persisted as plain text.

---

## 3. Post-Reboot Forensic Reconstruction (`gpu-crashlog last`)

After a host reboots unexpectedly, `gpu-crashlog last` answers one question deterministically: *"What were the final vitals and kernel messages recorded before this boot?"*

1. Read `/proc/stat` and extract the `btime <unix_epoch_seconds>` line — the kernel's authoritative timestamp for when the current boot started.
2. Format `btime` into local ISO-8601 seconds (`YYYY-MM-DDTHH:MM:SS`), matching both `vitals-*.tsv` column 0 and the 19-character prefix of `journalctl -o short-iso-precise`.
3. Glob and lexicographically sort `vitals-*.tsv` and `kernel-*.log`.
4. Retain lines whose first character is an ASCII digit (`0`–`9`) — automatically skipping TSV headers and `# START ...` boot markers — and whose 19-character timestamp prefix satisfies `line[:19] < bootISO`.
5. Keep the final `N` lines (default 12, configurable via `--lines`) across day boundaries, so a crash at `23:59:59` followed by a reboot at `00:00:30` still surfaces the previous day's closing rows.

*Clock caveat:* Lexicographic comparison on local timestamps assumes a monotonic wall clock across the crash boundary; on hosts that cross a fall-back DST transition or run without NTP sync, setting `TZ=UTC` in the systemd unit guarantees strictly monotonic ordering.

---

## 4. Operational Invariants

| Invariant | Mechanism |
|---|---|
| **Zero external dependencies** | Pure Go 1.22+ standard library; compiles offline to a single static binary. |
| **Bounded data loss on hard reset** | `fsync(2)` after every appended line in both `vitals` and `kernel` writers. |
| **No header duplication on restart** | `dailyWriter` writes `tsvHead` only when opening a new or zero-byte daily file. |
| **Safe retention pruning** | Hourly cleanup removes files older than `keep-days` **only** when their filename matches `vitals-*.tsv` or `kernel-*.log`; unrelated files in the directory are never touched. |
| **Clean shutdown** | `SIGINT` / `SIGTERM` cancels a shared `context.Context`, terminating both `nvidia-smi` and `journalctl` child processes and closing open file descriptors cleanly. |
| **Survival under pressure** | Reference systemd unit runs at `Nice=-10` and `OOMScoreAdjust=-900`. |

---

## 5. TSV Column Reference

`vitals-YYYYMMDD.tsv` contains exactly 21 tab-separated columns:

```
1.  iso_time        Local ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SS)
2.  uptime_s        /proc/uptime first field (seconds since boot)
3.  gpu_c           nvidia-smi temperature.gpu (°C) or "stale"
4.  gpu_w           nvidia-smi power.draw (W) or "stale"
5.  gpu_util        nvidia-smi utilization.gpu (%) or "stale"
6.  sm_mhz          nvidia-smi clocks.sm (MHz) or "stale"
7.  throttle        nvidia-smi clocks_event_reasons.active hex bitmask or "stale"
8.  pstate          nvidia-smi pstate (P0..P12) or "stale"
9.  zone_max_c      Max /sys/class/thermal/thermal_zone*/temp (°C, 1 decimal)
10. cpu_busy_pct    100 * (delta_total - delta_idle) / delta_total from /proc/stat
11. mem_avail_kb    MemAvailable from /proc/meminfo (KiB)
12. swap_free_kb    SwapFree from /proc/meminfo (KiB)
13. psi_mem_some10  /proc/pressure/memory "some" avg10 (%)
14. psi_mem_full10  /proc/pressure/memory "full" avg10 (%)
15. psi_cpu_some10  /proc/pressure/cpu "some" avg10 (%)
16. psi_io_full10   /proc/pressure/io "full" avg10 (%)
17. load1           /proc/loadavg 1-minute load average
18. eng_running     Active inference requests (sampled every 5 ticks; empty if disabled)
19. eng_queued      Queued inference requests (sampled every 5 ticks; empty if disabled)
20. sched_state     Tracked inference process state from /proc/<pid>/stat ("none" / "gone" / R / S / D / ...)
21. sched_wchan     Tracked inference process kernel wait channel from /proc/<pid>/wchan
```

A `# START <iso_time> boot_id=<uuid> pid=<pid> tick=<N>s` comment line is written once on daemon startup to mark recorder restarts and kernel `boot_id` transitions inside the daily TSV stream.

---

## 6. Re-Implementing in Another Stack

Any conforming implementation requires only:
1. Two daily-rotated append-only writers (`vitals-YYYYMMDD.tsv`, `kernel-YYYYMMDD.log`) that `fsync` after every line and emit the 21-column header only on empty/new files.
2. Two supervised async child followers (`nvidia-smi -lms` with a staleness TTL; `journalctl -k -f -n 0 -o short-iso-precise`).
3. A 1 Hz loop reading `/proc/stat`, `/proc/meminfo`, `/proc/pressure/{memory,cpu,io}`, `/proc/uptime`, `/proc/loadavg`, `/sys/class/thermal/thermal_zone*/temp`, and `/proc/<pid>/{comm,stat,wchan}`, with an optional 500 ms HTTP metrics probe gated behind explicit configuration.
4. A post-reboot `last` reader filtering lines lexicographically prior to `/proc/stat`'s `btime`.
