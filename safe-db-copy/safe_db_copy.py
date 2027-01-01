#!/usr/bin/env python3
"""safe_db_copy.py — size-checked, serialized SQLite scratch-copy helper.

Routes temporary test, inspection, and review copies of SQLite databases into
one canonical scratch directory (default: ``${TMPDIR:-/tmp}/safe-db-copy``),
serialized by an exclusive ``fcntl.flock`` lock, with automatic TTL sweeping of
expired copies (including ``-wal`` / ``-shm`` / ``-journal`` sidecars) and hard
volume free-space floor + scratch-cap enforcement checked BEFORE writing a byte.

Subcommands:
  copy --src PATH [--label NAME] [--scratch-dir DIR] [--floor-gb 12]
       [--max-scratch-gb 4] [--ttl-min 360] [--raw] [--json]
  cleanup [PATH ...] [--all] [--older-than-min M] [--scratch-dir DIR] [--json]
  status [--scratch-dir DIR] [--floor-gb 12] [--max-scratch-gb 4]

Python 3.10+, standard library only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import time

GIB = 1024 ** 3
HEADROOM_MULT = 1.10  # 10% headroom for WAL/SQLite page growth during backup
LOCK_NAME = ".copy.lock"
SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
SIDECARS = ("",) + SIDECAR_SUFFIXES

DEFAULT_FLOOR_GB = float(os.environ.get("SAFE_DB_COPY_FREE_FLOOR_GB", "12.0"))
DEFAULT_MAX_SCRATCH_GB = float(os.environ.get("SAFE_DB_SCRATCH_MAX_GB", "4.0"))
DEFAULT_TTL_MIN = float(os.environ.get("SAFE_DB_SCRATCH_TTL_MIN", "360"))


def default_scratch_dir() -> str:
    """Resolve the default scratch directory from SAFE_DB_SCRATCH_DIR or ${TMPDIR:-/tmp}/safe-db-copy."""
    override = os.environ.get("SAFE_DB_SCRATCH_DIR")
    if override:
        return override
    base_tmp = os.environ.get("TMPDIR") or "/tmp"
    return os.path.join(base_tmp, "safe-db-copy")


def _safe_label(label: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (label or "copy").strip()).strip("._-")
    return (s or "copy")[:48]


def _ensure_scratch(scratch_dir: str) -> str:
    os.makedirs(scratch_dir, mode=0o700, exist_ok=True)
    return os.path.realpath(scratch_dir)


def _strip_sidecar(path: str) -> str | None:
    for suf in SIDECAR_SUFFIXES:
        if path.endswith(suf):
            return path[: -len(suf)]
    return None


def _iter_scratch_files(scratch_dir: str) -> list[str]:
    try:
        entries = sorted(os.listdir(scratch_dir))
    except OSError:
        return []
    out: list[str] = []
    for name in entries:
        if name == LOCK_NAME:
            continue
        p = os.path.join(scratch_dir, name)
        if os.path.isfile(p) or os.path.islink(p):
            out.append(p)
    return out


def _remove_with_sidecars(base_path: str) -> tuple[int, int]:
    """Remove base_path plus -wal/-shm/-journal sidecars. Returns (files_removed, bytes_freed)."""
    removed = 0
    freed = 0
    for suf in SIDECARS:
        p = base_path + suf if suf else base_path
        try:
            st = os.lstat(p)
            os.unlink(p)
            removed += 1
            freed += st.st_size
        except FileNotFoundError:
            continue
        except OSError:
            continue
    return removed, freed


def sweep_expired(scratch_dir: str, ttl_min: float, now: float | None = None) -> tuple[int, int]:
    """Delete files in scratch_dir older than ttl_min minutes (plus sidecars). Returns (files_removed, bytes_freed)."""
    if ttl_min <= 0:
        return 0, 0
    t = time.time() if now is None else now
    cutoff = t - (ttl_min * 60.0)
    removed = 0
    freed = 0
    for p in _iter_scratch_files(scratch_dir):
        if _strip_sidecar(p) is not None:
            continue
        try:
            mt = os.lstat(p).st_mtime
        except OSError:
            continue
        if mt <= cutoff:
            r, f = _remove_with_sidecars(p)
            removed += r
            freed += f
    # Also clean orphaned sidecars whose base file is gone and older than cutoff
    for p in _iter_scratch_files(scratch_dir):
        base = _strip_sidecar(p)
        if base is not None and not os.path.exists(base):
            try:
                st = os.lstat(p)
                if st.st_mtime <= cutoff:
                    os.unlink(p)
                    removed += 1
                    freed += st.st_size
            except OSError:
                continue
    return removed, freed


def scratch_usage(scratch_dir: str) -> tuple[int, list[tuple[str, int, float]]]:
    """Return (total_bytes, [(name, size_bytes, age_min), ...]) for scratch_dir."""
    now = time.time()
    total = 0
    items: list[tuple[str, int, float]] = []
    for p in _iter_scratch_files(scratch_dir):
        try:
            st = os.lstat(p)
            total += st.st_size
            items.append((os.path.basename(p), st.st_size, max(0.0, (now - st.st_mtime) / 60.0)))
        except OSError:
            continue
    return total, items


def source_needed_bytes(src_path: str) -> int:
    """Estimated bytes needed for a copy of src_path (+ -wal/-journal if present) with 10% headroom."""
    total = os.path.getsize(src_path)
    for suf in ("-wal", "-journal"):
        try:
            total += os.path.getsize(src_path + suf)
        except FileNotFoundError:
            pass
    return int(math.ceil(total * HEADROOM_MULT))


def safe_copy(
    src_path: str,
    scratch_dir: str | None = None,
    label: str = "copy",
    floor_gb: float = DEFAULT_FLOOR_GB,
    max_scratch_gb: float = DEFAULT_MAX_SCRATCH_GB,
    ttl_min: float = DEFAULT_TTL_MIN,
    raw: bool = False,
    simulate_free_gb: float | None = None,
) -> dict:
    """Copy src_path into scratch_dir after acquiring an exclusive lock, sweeping expired files,
    and enforcing both the volume free-space floor and the scratch-dir size cap.

    Returns a result dictionary with ``ok=True`` or ``ok=False``.
    """
    src_real = os.path.realpath(os.path.expanduser(src_path))
    if not os.path.isfile(src_real):
        return {"ok": False, "error": "source_missing", "message": f"source file not found: {src_real}"}

    sdir = _ensure_scratch(os.path.expanduser(scratch_dir or default_scratch_dir()))
    lock_path = os.path.join(sdir, LOCK_NAME)
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            swept_n, swept_b = sweep_expired(sdir, ttl_min)
            needed = source_needed_bytes(src_real)
            used, items = scratch_usage(sdir)
            free_bytes = (
                int(simulate_free_gb * GIB)
                if simulate_free_gb is not None
                else shutil.disk_usage(sdir).free
            )
            floor_bytes = int(floor_gb * GIB)
            max_scratch_bytes = int(max_scratch_gb * GIB)
            projected_free = free_bytes - needed
            projected_scratch = used + needed

            if projected_free < floor_bytes:
                return {
                    "ok": False,
                    "error": "free_space_floor",
                    "avail_gb": round(free_bytes / GIB, 3),
                    "needed_gb": round(needed / GIB, 3),
                    "projected_free_gb": round(projected_free / GIB, 3),
                    "floor_gb": floor_gb,
                    "scratch_used_gb": round(used / GIB, 3),
                    "active_files": [n for n, _, _ in items],
                    "message": (
                        f"REFUSED: copying {os.path.basename(src_real)} (~{needed / GIB:.2f} GiB) would drop "
                        f"free space from {free_bytes / GIB:.2f} GiB to {projected_free / GIB:.2f} GiB, "
                        f"below floor {floor_gb:.2f} GiB (scratch holds {used / GIB:.2f} GiB across {len(items)} file(s)). "
                        f"Run safe_db_copy.py cleanup --all first."
                    ),
                }

            if max_scratch_gb > 0 and projected_scratch > max_scratch_bytes:
                return {
                    "ok": False,
                    "error": "scratch_cap",
                    "avail_gb": round(free_bytes / GIB, 3),
                    "needed_gb": round(needed / GIB, 3),
                    "scratch_used_gb": round(used / GIB, 3),
                    "projected_scratch_gb": round(projected_scratch / GIB, 3),
                    "max_scratch_gb": max_scratch_gb,
                    "active_files": [n for n, _, _ in items],
                    "message": (
                        f"REFUSED: scratch dir {sdir} already holds {used / GIB:.2f} GiB; adding ~{needed / GIB:.2f} GiB "
                        f"would reach {projected_scratch / GIB:.2f} GiB, over cap {max_scratch_gb:.2f} GiB "
                        f"(active: {', '.join(n for n, _, _ in items[:6])}). Clean up old copies first."
                    ),
                }

            base = _safe_label(label)
            stamp = f"{int(time.time())}_{os.getpid()}_{time.time_ns() % 100000:05d}"
            dst = os.path.join(sdir, f"{base}_{stamp}.db")
            try:
                if raw:
                    shutil.copy2(src_real, dst)
                else:
                    # Plain connect + PRAGMA query_only=ON (never URI mode=ro: WAL
                    # sidecars require shared-memory mapping to read uncheckpointed frames).
                    sconn = sqlite3.connect(src_real, timeout=30)
                    dconn = None
                    try:
                        sconn.execute("PRAGMA query_only=ON")
                        dconn = sqlite3.connect(dst)
                        sconn.backup(dconn)
                    finally:
                        if dconn is not None:
                            dconn.close()
                        sconn.close()
            except Exception as e:
                _remove_with_sidecars(dst)
                return {"ok": False, "error": "copy_failed", "message": f"{type(e).__name__}: {e}"}
            except BaseException:
                _remove_with_sidecars(dst)
                raise

            return {
                "ok": True,
                "path": dst,
                "size_bytes": os.path.getsize(dst),
                "swept_files": swept_n,
                "swept_bytes": swept_b,
                "avail_after_est_gb": round(projected_free / GIB, 3),
                "floor_gb": floor_gb,
            }
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def cleanup(
    paths: list[str] | None = None,
    scratch_dir: str | None = None,
    all_files: bool = False,
    older_than_min: float | None = None,
) -> dict:
    """Remove scratch DB copies safely within scratch_dir (refusing paths outside it)."""
    sdir = _ensure_scratch(os.path.expanduser(scratch_dir or default_scratch_dir()))
    lock_path = os.path.join(sdir, LOCK_NAME)
    removed = 0
    freed = 0
    refused: list[str] = []
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if all_files:
                for p in _iter_scratch_files(sdir):
                    if _strip_sidecar(p) is not None:
                        continue
                    r, f = _remove_with_sidecars(p)
                    removed += r
                    freed += f
                # Catch any orphaned sidecars
                for p in _iter_scratch_files(sdir):
                    try:
                        st = os.lstat(p)
                        os.unlink(p)
                        removed += 1
                        freed += st.st_size
                    except OSError:
                        pass
            elif older_than_min is not None:
                removed, freed = sweep_expired(sdir, older_than_min)
            else:
                for raw_p in (paths or []):
                    rp = os.path.realpath(os.path.expanduser(raw_p))
                    if os.path.dirname(rp) != sdir or os.path.basename(rp) == LOCK_NAME:
                        refused.append(raw_p)
                        continue
                    r, f = _remove_with_sidecars(rp)
                    removed += r
                    freed += f
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return {"ok": not refused, "removed": removed, "freed_bytes": freed, "refused": refused}


def status(
    scratch_dir: str | None = None,
    floor_gb: float = DEFAULT_FLOOR_GB,
    max_scratch_gb: float = DEFAULT_MAX_SCRATCH_GB,
) -> dict:
    """Return volume free space and scratch directory usage summary."""
    sdir = _ensure_scratch(os.path.expanduser(scratch_dir or default_scratch_dir()))
    du = shutil.disk_usage(sdir)
    used, items = scratch_usage(sdir)
    return {
        "scratch_dir": sdir,
        "volume_total_gb": round(du.total / GIB, 2),
        "volume_free_gb": round(du.free / GIB, 2),
        "floor_gb": floor_gb,
        "max_scratch_gb": max_scratch_gb,
        "scratch_used_gb": round(used / GIB, 3),
        "files": [
            {"name": n, "mb": round(sz / (1024 ** 2), 1), "age_min": round(age, 1)}
            for n, sz, age in items
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Size-checked, flock-serialized SQLite scratch database copy helper."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("copy", help="make a size-checked SQLite backup in the canonical scratch dir")
    pc.add_argument("--src", required=True, help="path to source SQLite database")
    pc.add_argument("--label", default="copy", help="sanitized filename prefix for the scratch copy")
    pc.add_argument(
        "--scratch-dir",
        default=None,
        help="scratch directory (default: $SAFE_DB_SCRATCH_DIR or ${TMPDIR:-/tmp}/safe-db-copy)",
    )
    pc.add_argument("--floor-gb", type=float, default=DEFAULT_FLOOR_GB)
    pc.add_argument("--max-scratch-gb", type=float, default=DEFAULT_MAX_SCRATCH_GB)
    pc.add_argument("--ttl-min", type=float, default=DEFAULT_TTL_MIN)
    pc.add_argument("--raw", action="store_true", help="raw file copy instead of sqlite3 online backup")
    pc.add_argument("--simulate-free-gb", type=float, default=None, help="override free space for testing")
    pc.add_argument("--json", action="store_true")

    pl = sub.add_parser("cleanup", help="remove scratch DB copies without shell globbing")
    pl.add_argument("paths", nargs="*")
    pl.add_argument("--all", action="store_true")
    pl.add_argument("--older-than-min", type=float, default=None)
    pl.add_argument("--scratch-dir", default=None)
    pl.add_argument("--json", action="store_true")

    ps = sub.add_parser("status", help="show volume free space and scratch dir usage")
    ps.add_argument("--scratch-dir", default=None)
    ps.add_argument("--floor-gb", type=float, default=DEFAULT_FLOOR_GB)
    ps.add_argument("--max-scratch-gb", type=float, default=DEFAULT_MAX_SCRATCH_GB)

    args = ap.parse_args(argv)
    if args.cmd == "copy":
        res = safe_copy(
            src_path=args.src,
            scratch_dir=args.scratch_dir,
            label=args.label,
            floor_gb=args.floor_gb,
            max_scratch_gb=args.max_scratch_gb,
            ttl_min=args.ttl_min,
            raw=args.raw,
            simulate_free_gb=args.simulate_free_gb,
        )
        if args.json:
            print(json.dumps(res))
        elif res["ok"]:
            print(res["path"])
        else:
            print(res["message"], file=sys.stderr)
        return 0 if res["ok"] else 2

    if args.cmd == "cleanup":
        if not args.all and args.older_than_min is None and not args.paths:
            print("cleanup: pass PATH(s), --all, or --older-than-min M", file=sys.stderr)
            return 2
        if args.older_than_min is not None and args.older_than_min <= 0:
            print("cleanup: --older-than-min must be > 0 (use --all to remove every copy)", file=sys.stderr)
            return 2
        res = cleanup(
            paths=args.paths,
            scratch_dir=args.scratch_dir,
            all_files=args.all,
            older_than_min=args.older_than_min,
        )
        if args.json:
            print(json.dumps(res))
        else:
            print(f"cleanup: removed {res['removed']} file(s), freed {res['freed_bytes'] / (1024 ** 2):.1f} MiB")
            if res["refused"]:
                print(f"cleanup: REFUSED paths outside scratch dir: {res['refused']}", file=sys.stderr)
        return 0 if res["ok"] else 2

    if args.cmd == "status":
        print(json.dumps(status(args.scratch_dir, args.floor_gb, args.max_scratch_gb), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
