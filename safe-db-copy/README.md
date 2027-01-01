# `safe-db-copy`

Zero-dependency Python 3.10+ helper for creating size-checked, `flock`-serialized SQLite scratch copies with automatic TTL cleanup and disk-floor protection.

See [WHITEPAPER.md](WHITEPAPER.md) for the failure modes, locking and capacity invariants, WAL backup semantics, and cleanup safety boundaries.

## What it solves

When tests, reviewers, or concurrent subagents copy a live SQLite database into ad-hoc paths, four failure modes recur:

- **Disk exhaustion from parallel copies:** Multiple agents simultaneously duplicate a multi-hundred-MB database before any single copy finishes, filling the volume and triggering `disk I/O error` in live services.
- **Orphaned scratch files & sidecars:** Failed or interrupted runs leave behind `.db`, `-wal`, `-shm`, and `-journal` files indefinitely.
- **Torn or stale WAL copies:** Plain `cp foo.db bar.db` misses committed but uncheckpointed frames sitting in `foo.db-wal` and can produce a corrupt snapshot if a checkpoint runs concurrently.
- **Unsafe shell cleanup:** Ad-hoc `rm /tmp/*.db` commands fail on strict shells (`nomatch`) or risk deleting unrelated files.

`safe_db_copy.py` centralizes scratch copies into one canonical directory (`${TMPDIR:-/tmp}/safe-db-copy` by default), serializes every copy and cleanup with `fcntl.flock`, sweeps expired copies and sidecars, verifies both a hard volume free-space floor and a scratch-directory size cap **before writing a single byte**, and uses SQLite's online backup API (`sqlite3.Connection.backup`).

## Requirements

- Python 3.10+ (standard library only: `fcntl`, `sqlite3`, `shutil`)
- POSIX platform supporting `fcntl.flock` (macOS, Linux, BSD)

## Run tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
```

## Usage

### 1. Create a verified scratch copy

`--src` is always required:

```bash
# Prints the newly created scratch DB path to stdout
COPY_PATH="$(python3 safe_db_copy.py copy --src /path/to/app.db --label unit-test)"

# Structured JSON output with size, sweep, and free-space metadata
python3 safe_db_copy.py copy --src /path/to/app.db --label review --json
```

### 2. Inspect disk floor and scratch directory usage

```bash
python3 safe_db_copy.py status
```

### 3. Clean up copies safely (no shell globbing)

```bash
# Remove specific copy (and its -wal/-shm/-journal sidecars)
python3 safe_db_copy.py cleanup "$COPY_PATH"

# Remove copies older than 60 minutes
python3 safe_db_copy.py cleanup --older-than-min 60

# Remove every copy in the scratch directory
python3 safe_db_copy.py cleanup --all
```

### 4. Python library API

```python
from safe_db_copy import cleanup, safe_copy, status

res = safe_copy(
    src_path="/path/to/app.db",
    label="eval-run",
    floor_gb=12.0,
    max_scratch_gb=4.0,
    ttl_min=360.0,
)
if not res["ok"]:
    raise RuntimeError(res["message"])

try:
    scratch_db = res["path"]
    # ... run tests or analysis against scratch_db ...
finally:
    cleanup(paths=[res["path"]])
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `SAFE_DB_SCRATCH_DIR` | `${TMPDIR:-/tmp}/safe-db-copy` | Canonical directory for all scratch copies and `.copy.lock` |
| `SAFE_DB_COPY_FREE_FLOOR_GB` | `12.0` | Minimum free disk space (GiB) that must remain on the volume after the projected copy |
| `SAFE_DB_SCRATCH_MAX_GB` | `4.0` | Hard upper bound (GiB) on cumulative files inside the scratch directory (`0` disables cap) |
| `SAFE_DB_SCRATCH_TTL_MIN` | `360` | Default age threshold (minutes) for automatic TTL expiry sweeps before each copy |

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Copy created, cleanup completed with zero refused paths, or `status` printed |
| `2` | Refused (`source_missing`, `free_space_floor`, `scratch_cap`, `copy_failed`, invalid arguments, or cleanup path outside scratch directory) |

## License

MIT — see [LICENSE](../LICENSE).
