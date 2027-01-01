#!/usr/bin/env python3
"""Shared stdin payload reader and optional JSONL audit logger for PreToolUse guards.

Contract:
- read_payload() always returns a dict, never raises. Empty dict {} signals a
  malformed, empty, or non-object payload so fail-open hooks can exit cleanly.
- log_event() appends a single JSONL record ONLY when AGENT_GUARD_LOG is set in
  the environment. Logging is best-effort and never alters a guard's verdict.
"""
from __future__ import annotations

import datetime
import json
import os
import sys
from typing import IO, Any


def read_payload(stream: IO[str] | None = None) -> dict[str, Any]:
    """Read a PreToolUse JSON payload from stdin (or stream). Always returns a dict."""
    try:
        data = json.load(stream if stream is not None else sys.stdin)
    except Exception:  # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}


def log_event(guard: str, verdict: str, preview: str = "") -> None:
    """Append a metadata JSONL audit entry when AGENT_GUARD_LOG is configured."""
    path = os.environ.get("AGENT_GUARD_LOG", "").strip()
    if not path:
        return
    try:
        record = {
            "ts": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "guard": guard,
            "verdict": verdict,
            "preview": str(preview)[:200],
        }
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass
