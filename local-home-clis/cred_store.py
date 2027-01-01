#!/usr/bin/env python3
"""cred_store.py — stdlib-only credential & atomic rotating-token helper.

Supports two credential sources with strict precedence:
  1. Environment variables (highest priority)
  2. Optional 0600 JSON file (default: ~/.config/local-home-clis/<tool>.json,
     overridable via --creds or a tool-specific environment variable)

Also provides POSIX file locking (fcntl.flock), atomic 0600 JSON writes with
fsync, and double-checked locking for rotating OAuth2 refresh tokens so
concurrent callers never double-spend a single-use refresh token.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator


def config_dir() -> Path:
    base = os.environ.get("LOCAL_HOME_CLIS_CONFIG_DIR")
    if base:
        return Path(base).expanduser()
    return Path.home() / ".config" / "local-home-clis"


def cache_dir() -> Path:
    base = os.environ.get("LOCAL_HOME_CLIS_CACHE_DIR")
    if base:
        return Path(base).expanduser()
    return Path.home() / ".cache" / "local-home-clis"


def default_creds_path(tool: str) -> Path:
    return config_dir() / f"{tool}.json"


def resolve_creds_path(
    tool: str,
    creds_path: str | Path | None = None,
    env_file_var: str | None = None,
) -> Path:
    if creds_path:
        return Path(creds_path).expanduser()
    if env_file_var:
        env_val = os.environ.get(env_file_var)
        if env_val:
            return Path(env_val).expanduser()
    return default_creds_path(tool)


def read_json(path: str | Path) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def write_json_atomic(path: str | Path, obj: Any, mode: int = 0o600) -> Path:
    """Atomically write JSON with explicit file permissions and fsync."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(target))
    except BaseException:
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise
    return target


@contextmanager
def file_lock(lock_path: str | Path, mode: int = 0o600) -> Iterator[None]:
    """Exclusive advisory POSIX file lock using fcntl.flock."""
    path = Path(lock_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, mode)
    try:
        os.fchmod(fd, mode)
    except OSError:
        pass
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def load_config_file(
    tool: str,
    creds_path: str | Path | None = None,
    env_file_var: str | None = None,
) -> dict[str, Any]:
    """Load the raw JSON object from a tool's config/credentials file."""
    path = resolve_creds_path(tool, creds_path=creds_path, env_file_var=env_file_var)
    data = read_json(path)
    return data if isinstance(data, dict) else {}


def load_creds(
    tool: str,
    env_map: dict[str, str],
    creds_path: str | Path | None = None,
    env_file_var: str | None = None,
) -> dict[str, str]:
    """Load string credentials with environment variables taking precedence over file."""
    creds: dict[str, str] = {}
    file_data = load_config_file(tool, creds_path=creds_path, env_file_var=env_file_var)

    for key in env_map:
        raw = file_data.get(key)
        if raw is not None:
            val = str(raw).strip()
            if val and not (val.startswith("<") and val.endswith(">")):
                creds[key] = val

    for key, env_var in env_map.items():
        val = os.environ.get(env_var)
        if val is not None and val.strip():
            creds[key] = val.strip()

    return creds


def save_creds(
    tool: str,
    updates: dict[str, Any],
    creds_path: str | Path | None = None,
    env_file_var: str | None = None,
    mode: int = 0o600,
) -> Path:
    """Merge key/value updates into a tool's 0600 JSON credentials file under a lock."""
    path = resolve_creds_path(tool, creds_path=creds_path, env_file_var=env_file_var)
    lock_path = path.parent / f"{path.name}.lock"
    with file_lock(lock_path, mode=mode):
        existing = read_json(path)
        merged = dict(existing) if isinstance(existing, dict) else {}
        merged.update(updates)
        return write_json_atomic(path, merged, mode=mode)


def rotate_token(
    token_path: str | Path,
    is_fresh: Callable[[dict[str, Any] | None], bool],
    refresh_fn: Callable[[dict[str, Any] | None], dict[str, Any]],
    lock_path: str | Path | None = None,
    force: bool = False,
    mode: int = 0o600,
) -> dict[str, Any]:
    """Return a fresh token dict, refreshing atomically under an exclusive flock.

    Uses double-checked locking: if another process already rotated the token
    while this caller waited for the lock, the freshly persisted token is
    reused instead of re-spending the invalidated prior refresh token.
    """
    path = Path(token_path).expanduser()
    tok = read_json(path)
    if not isinstance(tok, dict):
        tok = None
    if not force and is_fresh(tok):
        assert tok is not None
        return tok

    lpath = Path(lock_path).expanduser() if lock_path else path.parent / f"{path.name}.lock"
    with file_lock(lpath, mode=mode):
        latest = read_json(path)
        if not isinstance(latest, dict):
            latest = tok
        if is_fresh(latest):
            prev_rt = tok.get("refresh_token") if tok else None
            curr_rt = latest.get("refresh_token") if latest else None
            if not force or (curr_rt and curr_rt != prev_rt):
                assert latest is not None
                return latest
        new_tok = refresh_fn(latest)
        write_json_atomic(path, new_tok, mode=mode)
        return new_tok
