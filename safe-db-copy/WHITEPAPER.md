# Serialized, Capacity-Guarded SQLite Scratch Copies for Multi-Agent Workloads

## 1. Problem & Failure Modes

Automated test suites, code reviewers, and parallel agent sub-tasks frequently require an isolated copy of a live SQLite database to run destructive migrations, query benchmarks, or read-only forensic checks without risking the production file. Uncoordinated copying introduces four operational failure modes:

1. **Thundering-herd disk exhaustion:** $N$ concurrent agents each check free space (or skip checking), conclude there is room for one copy, and simultaneously duplicate a large database. Total write volume scales as $N \times \text{size}$, exhausting the host volume and causing live SQLite writers elsewhere on the machine to fail with `SQLITE_IOERR`.
2. **Unbounded scratch accumulation:** Crashed test processes leave behind `.db` files plus `-wal`, `-shm`, and `-journal` sidecars in scattered temporary directories that are never reaped.
3. **Inconsistent WAL snapshots:** Copying only the main `.db` file with `cp` or `shutil.copy2` misses committed frames residing in the uncheckpointed `-wal` file and can capture torn pages if a checkpoint executes concurrently. Conversely, opening a WAL database with SQLite URI `mode=ro` fails or behaves unpredictably when `-shm` shared-memory indexing is required.
4. **Destructive cleanup hazards:** Relying on shell globs (`rm /tmp/scratch/*.db*`) fails under strict shells when no files match and creates path-traversal risk when paths are constructed from untrusted labels or arguments.

`safe_db_copy.py` eliminates these failure modes by combining an exclusive `fcntl.flock` critical section, pre-copy TTL sweeping, dual capacity gates, SQLite online backup, and strictly confined cleanup.

---

## 2. Core Invariants

1. **Serialized check-sweep-copy critical section:** Every `copy` and `cleanup` operation acquires an exclusive advisory lock (`fcntl.LOCK_EX`) on `<scratch_dir>/.copy.lock`. TTL sweeping, usage measurement, capacity admission checks, and the full database backup execute atomically with respect to all other callers using the same scratch directory.
2. **Fail before writing a byte:** Projected space requirements are evaluated *before* opening the destination file. If either the volume free-space floor or the scratch-directory cap would be violated, the request fails immediately with structured diagnostics (`free_space_floor` or `scratch_cap`) and writes zero bytes.
3. **WAL-aware headroom estimation:** Projected copy size sums the main database file plus any existing `-wal` and `-journal` sidecars, multiplied by a `1.10` (10%) headroom factor (`HEADROOM_MULT`) to account for page allocation and WAL growth during backup.
4. **Consistent, read-only online backup:** The source database is opened with a standard `sqlite3.connect(src, timeout=30)` followed by `PRAGMA query_only=ON`, then copied via `sconn.backup(dconn)`. `PRAGMA query_only=ON` prevents any write to the source while still permitting SQLite to map the `-shm` WAL index and capture all committed uncheckpointed WAL frames cleanly while excluding uncommitted transactions.
5. **Cleanup confinement:** Explicit-path `cleanup` resolves every argument with `os.path.realpath` and refuses any path whose parent directory is not the canonical `scratch_dir` or whose basename is `.copy.lock`.

---

## 3. Operational Pipeline

### 3.1 `safe_copy()` Execution Flow

```
1. Validate source file exists (`os.path.isfile(realpath(src))`).
2. Ensure canonical `scratch_dir` exists with mode `0o700`.
3. Open `<scratch_dir>/.copy.lock` and acquire `flock(LOCK_EX)`.
4. Inside lock:
   a. Sweep expired entries older than `ttl_min` (base files + sidecars + orphaned sidecars).
   b. Compute `needed = ceil((size(src) + size(src-wal) + size(src-journal)) * 1.10)`.
   c. Measure current `used` bytes across `scratch_dir` (excluding `.copy.lock`).
   d. Measure volume `free_bytes` via `shutil.disk_usage(scratch_dir).free`.
   e. Gate 1 (volume floor): if `free_bytes - needed < floor_bytes` -> return `free_space_floor`.
   f. Gate 2 (scratch cap): if `max_scratch_gb > 0` and `used + needed > max_scratch_bytes` -> return `scratch_cap`.
   g. Generate unique destination `<safe_label>_<epoch>_<pid>_<ns5>.db`.
   h. Execute SQLite online backup (or `shutil.copy2` if `--raw` is requested).
   i. On any exception or `BaseException` (e.g. `KeyboardInterrupt`), unlink destination and all sidecars before returning/re-raising.
5. Release `flock(LOCK_UN)` in `finally`.
```

### 3.2 Two-Pass TTL Sweep & Sidecar Lifecycle

SQLite scratch copies opened by downstream tests frequently generate `-wal`, `-shm`, and `-journal` sidecars whose modification times may be newer than the base `.db` file, or that may remain orphaned if a process deleted only the base `.db`. `sweep_expired()` runs in two passes:

1. **Base-file pass:** Iterates all non-sidecar files in `scratch_dir`. Any file with `lstat().st_mtime <= now - ttl_min * 60` is unlinked along with its `-wal`, `-shm`, and `-journal` siblings (`_remove_with_sidecars`), regardless of the sidecars' own timestamps.
2. **Orphan-sidecar pass:** Iterates remaining `-wal`, `-shm`, and `-journal` files. If the corresponding base file does not exist and the sidecar's `st_mtime <= cutoff`, the orphan is unlinked.

### 3.3 Filename Sanitization & Confinement

- Labels passed via `--label` are sanitized with `re.sub(r"[^A-Za-z0-9_.-]+", "_", ...)` stripped of leading/trailing punctuation and capped at 48 characters, preventing path separators or hidden dotfiles from escaping `scratch_dir`.
- Explicit cleanup resolves symlinks via `os.path.realpath` before comparing `os.path.dirname(rp) == sdir`, preventing symlink-escape or `..` traversal deletions outside the scratch directory.

---

## 4. Failure Boundaries & Non-Goals

| Scenario | Behavior |
|---|---|
| Missing `--src` argument | CLI exits `2` via `argparse` (no implicit default database path). |
| Source database does not exist | Returns `{"ok": false, "error": "source_missing"}` (CLI exit `2`) without creating scratch artifacts. |
| Concurrent writers exceeding `max_scratch_gb` | Serialized by `flock`; first $K$ callers within budget succeed, remaining callers fail fast with `scratch_cap` before allocating bytes. |
| Interrupted backup (`SIGINT` / disk error) | `BaseException` / `Exception` handlers remove partial destination `.db` and any sidecars; lock is released via `finally`. |
| `--raw` mode on active WAL DB | Explicitly opt-in (`shutil.copy2` of main file only). Documented as non-transactional; default online backup should be used for live WAL databases. |
| Non-goal: cross-host / NFS locking | Relies on local POSIX `fcntl.flock` semantics; scratch directories should reside on local disk (`${TMPDIR:-/tmp}`). |
