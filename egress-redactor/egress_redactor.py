#!/usr/bin/env python3
"""egress_redactor.py — Streaming & non-streaming egress secret redactor for LLM routers.

Scrubs high-confidence secrets from model outputs — both non-streaming JSON
responses (OpenAI `/v1/chat/completions`, `/v1/completions`, Anthropic
`/v1/messages`) and live SSE streams, including `reasoning_content`, `reasoning`,
and `tool_calls` arguments — before bytes leave an inference gateway.

Design:
- Pure Python stdlib; linear-time regexes (no nested quantifiers / catastrophic
  backtracking).
- Exact literal matching for custom local tokens loaded in memory at startup via
  `EGRESS_SECRET_FILES` (colon-separated file paths) or `reload_custom_tokens()`
  (never logged or printed).
- Streaming SSE uses a per-field holdback buffer (default 160 chars) so secrets
  split across arbitrary SSE delta boundaries cannot leak before flush; remaining
  buffered text is flushed cleanly before `finish_reason`, `[DONE]`, or EOF.
- Action on hit: replace inline with `[REDACTED:<kind>]` and log metadata ONLY
  (`ts`, `model`, `path`, `field`, `kind` — NEVER the matched secret bytes).
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from typing import Any, BinaryIO

DEFAULT_HOLDBACK = 160
LOG_PATH = os.path.expanduser(os.environ.get("EGRESS_REDACT_LOG", "~/.cache/egress_redactions.jsonl"))

# High-confidence, linear-time secret patterns (ordered most-specific first).
# Each entry is (kind, compiled_regex, replacement_template).
_SECRET_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----[\s\S]{0,8192}?-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----"),
        "[REDACTED:private_key]",
    ),
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----"),
        "[REDACTED:private_key]",
    ),
    (
        "anthropic_key",
        re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED:anthropic_key]",
    ),
    (
        "openai_key",
        re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED:openai_key]",
    ),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
        "[REDACTED:github_token]",
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        "[REDACTED:google_api_key]",
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED:aws_access_key]",
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
        "[REDACTED:slack_token]",
    ),
    (
        "fal_key",
        re.compile(r"\bfal_sk_[A-Za-z0-9_-]{16,}:[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED:fal_key]",
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED:jwt]",
    ),
    (
        "bearer_token",
        re.compile(r"(\bBearer[ \t]+)[A-Za-z0-9._~+/=-]{24,}\b"),
        r"\1[REDACTED:bearer_token]",
    ),
]

_STATS_LOCK = threading.Lock()
_STATS: dict[str, Any] = {
    "enabled": True,
    "total_redactions": 0,
    "by_kind": {},
    "last_hit_ts": 0.0,
}


def _env_secret_files() -> list[str]:
    raw = os.environ.get("EGRESS_SECRET_FILES", "").strip()
    if not raw:
        return []
    return [os.path.expanduser(p.strip()) for p in raw.split(os.pathsep) if p.strip()]


def _load_custom_tokens(
    extra_tokens: list[str] | None = None,
    secret_files: list[str] | None = None,
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    paths = _env_secret_files() if secret_files is None else secret_files
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                val = fh.read().strip()
        except OSError:
            continue
        if len(val) >= 16 and val not in seen:
            seen.add(val)
            found.append(val)
    for val in extra_tokens or []:
        s = (val or "").strip()
        if len(s) >= 16 and s not in seen:
            seen.add(s)
            found.append(s)
    # Longest first so a superstring token matches before a substring
    found.sort(key=len, reverse=True)
    return found


_CUSTOM_TOKENS: list[str] = _load_custom_tokens()


def reload_custom_tokens(
    extra_tokens: list[str] | None = None,
    secret_files: list[str] | None = None,
) -> int:
    """Reload exact-match custom secret tokens in memory. Returns count loaded."""
    global _CUSTOM_TOKENS
    _CUSTOM_TOKENS = _load_custom_tokens(extra_tokens=extra_tokens, secret_files=secret_files)
    return len(_CUSTOM_TOKENS)


def stats() -> dict[str, Any]:
    with _STATS_LOCK:
        return {
            "enabled": True,
            "total_redactions": int(_STATS["total_redactions"]),
            "by_kind": dict(_STATS["by_kind"]),
            "last_hit_ts": float(_STATS["last_hit_ts"]),
            "custom_tokens_loaded": len(_CUSTOM_TOKENS),
        }


def _record_hits(hits: list[dict[str, Any]]) -> None:
    if not hits:
        return
    now = time.time()
    with _STATS_LOCK:
        _STATS["total_redactions"] += len(hits)
        _STATS["last_hit_ts"] = now
        by_kind = _STATS["by_kind"]
        for h in hits:
            k = h["kind"]
            by_kind[k] = int(by_kind.get(k, 0)) + 1
    for h in hits:
        rec = {
            "ts": round(now, 3),
            "kind": h["kind"],
            "model": h.get("model", ""),
            "path": h.get("path", ""),
            "field": h.get("field", ""),
        }
        print(
            f"[egress-redactor] REDACTED kind={rec['kind']} model={rec['model']!r} "
            f"path={rec['path']!r} field={rec['field']!r}",
            file=sys.stderr,
            flush=True,
        )
        try:
            parent = os.path.dirname(os.path.abspath(LOG_PATH))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(LOG_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass


def redact_text(
    text: str,
    *,
    model: str = "",
    path: str = "",
    field: str = "",
    tokens: list[str] | None = None,
    record: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Scan `text` and replace any high-confidence secrets inline.
    Returns `(redacted_text, hits)` where `hits` contains metadata only (never secret bytes)."""
    if not text or not isinstance(text, str):
        return text, []

    out = text
    hits: list[dict[str, Any]] = []

    # 1. Exact custom tokens first (before generic Bearer rule)
    tok_list = _CUSTOM_TOKENS if tokens is None else tokens
    for tok in tok_list:
        if tok and tok in out:
            n = out.count(tok)
            out = out.replace(tok, "[REDACTED:custom_token]")
            for _ in range(n):
                hits.append({"kind": "custom_token", "model": model, "path": path, "field": field})

    # 2. High-confidence pattern rules
    for kind, rx, repl in _SECRET_RULES:
        out, n = rx.subn(repl, out)
        if n:
            for _ in range(n):
                hits.append({"kind": kind, "model": model, "path": path, "field": field})

    if hits and record:
        _record_hits(hits)
    return out, hits


def redact_response_obj(
    obj: Any,
    *,
    model: str = "",
    path: str = "",
    tokens: list[str] | None = None,
    record: bool = True,
) -> tuple[Any, list[dict[str, Any]]]:
    """Scrub a non-streaming OpenAI/Anthropic JSON response object in place (returns `(obj, hits)`)."""
    if not isinstance(obj, dict):
        return obj, []
    eff_model = model or str(obj.get("model") or "")
    all_hits: list[dict[str, Any]] = []

    def _scrub_str(val: Any, fld: str) -> Any:
        if not isinstance(val, str) or not val:
            return val
        red, hits = redact_text(val, model=eff_model, path=path, field=fld, tokens=tokens, record=False)
        all_hits.extend(hits)
        return red

    # OpenAI /v1/chat/completions and /v1/completions
    choices = obj.get("choices")
    if isinstance(choices, list):
        for idx, ch in enumerate(choices):
            if not isinstance(ch, dict):
                continue
            if isinstance(ch.get("text"), str):
                ch["text"] = _scrub_str(ch["text"], f"choices[{idx}].text")
            msg = ch.get("message")
            if isinstance(msg, dict):
                for fld in ("content", "reasoning_content", "reasoning"):
                    if isinstance(msg.get(fld), str):
                        msg[fld] = _scrub_str(msg[fld], f"choices[{idx}].message.{fld}")
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for tidx, tc in enumerate(tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function")
                        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                            fn["arguments"] = _scrub_str(
                                fn["arguments"], f"choices[{idx}].message.tool_calls[{tidx}].arguments"
                            )

    # Anthropic /v1/messages
    content = obj.get("content")
    if isinstance(content, list):
        for idx, blk in enumerate(content):
            if not isinstance(blk, dict):
                continue
            if isinstance(blk.get("text"), str):
                blk["text"] = _scrub_str(blk["text"], f"content[{idx}].text")
            if isinstance(blk.get("thinking"), str):
                blk["thinking"] = _scrub_str(blk["thinking"], f"content[{idx}].thinking")
            if isinstance(blk.get("input"), dict):
                raw_in = json.dumps(blk["input"])
                red_in, hits = redact_text(
                    raw_in, model=eff_model, path=path, field=f"content[{idx}].input", tokens=tokens, record=False
                )
                if hits:
                    all_hits.extend(hits)
                    try:
                        blk["input"] = json.loads(red_in)
                    except ValueError:
                        pass

    if all_hits and record:
        _record_hits(all_hits)
    return obj, all_hits


class SSERedactor:
    """Streaming OpenAI/Anthropic SSE egress redactor with per-field holdback buffer.

    Feed raw upstream bytes into `feed(chunk)` -> yields redacted bytes to send downstream.
    Call `finish()` at EOF to flush any remaining buffered text.
    """

    def __init__(
        self,
        *,
        model: str = "",
        path: str = "",
        holdback: int = DEFAULT_HOLDBACK,
        tokens: list[str] | None = None,
        record: bool = True,
    ) -> None:
        self.model = model
        self.path = path
        self.holdback = max(0, int(holdback))
        self.tokens = tokens
        self.record = record
        self._line_buf = ""
        # key -> {"buf": str, "template": dict, "field": str, "meta": dict}
        self._streams: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.hits: list[dict[str, Any]] = []

    def _emit_chunk(self, obj: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(obj, separators=(',', ':'))}\n\n".encode("utf-8")

    def _append_and_drain(
        self,
        key: tuple[Any, ...],
        piece: str,
        template: dict[str, Any],
        field_name: str,
        meta: dict[str, Any] | None = None,
    ) -> str:
        st = self._streams.get(key)
        if st is None:
            st = {"buf": "", "template": template, "field": field_name, "meta": dict(meta or {})}
            self._streams[key] = st
        else:
            st["template"] = template
            if meta:
                for k, v in meta.items():
                    if v is not None and k not in st["meta"]:
                        st["meta"][k] = v
        st["buf"] += piece
        red, hits = redact_text(
            st["buf"],
            model=self.model or str(template.get("model") or ""),
            path=self.path,
            field=field_name,
            tokens=self.tokens,
            record=self.record,
        )
        if hits:
            self.hits.extend(hits)
        st["buf"] = red
        if self.holdback == 0 or len(st["buf"]) <= self.holdback:
            return ""
        emit = st["buf"][: -self.holdback]
        st["buf"] = st["buf"][-self.holdback :]
        return emit

    def _flush_all(self) -> list[bytes]:
        out: list[bytes] = []
        for key, st in list(self._streams.items()):
            buf = st["buf"]
            if not buf:
                continue
            red, hits = redact_text(
                buf,
                model=self.model or str(st["template"].get("model") or ""),
                path=self.path,
                field=st["field"],
                tokens=self.tokens,
                record=self.record,
            )
            if hits:
                self.hits.extend(hits)
            st["buf"] = ""
            if not red:
                continue
            tpl = dict(st["template"])
            kind = key[0]
            if kind == "choice_field":
                _, cidx, fld = key
                tpl["choices"] = [{"index": cidx, "delta": {fld: red}, "finish_reason": None}]
                tpl.pop("usage", None)
                out.append(self._emit_chunk(tpl))
            elif kind == "tool_arg":
                _, cidx, tidx = key
                tc_delta: dict[str, Any] = {"index": tidx, "function": {"arguments": red}}
                tpl["choices"] = [{"index": cidx, "delta": {"tool_calls": [tc_delta]}, "finish_reason": None}]
                tpl.pop("usage", None)
                out.append(self._emit_chunk(tpl))
            elif kind == "comp_text":
                _, cidx = key
                tpl["choices"] = [{"index": cidx, "text": red, "finish_reason": None}]
                tpl.pop("usage", None)
                out.append(self._emit_chunk(tpl))
        self._streams.clear()
        return out

    def _process_line(self, line: str) -> bytes:
        stripped = line.strip()
        if not stripped:
            return b""
        if not stripped.startswith("data:"):
            return (line + "\n").encode("utf-8")
        payload_str = stripped[5:].strip()
        if payload_str == "[DONE]":
            flushed = b"".join(self._flush_all())
            return flushed + b"data: [DONE]\n\n"
        try:
            ev = json.loads(payload_str)
        except ValueError:
            return (line + "\n\n").encode("utf-8")
        if not isinstance(ev, dict):
            return (line + "\n\n").encode("utf-8")

        if ev.get("model") and not self.model:
            self.model = str(ev["model"])

        choices = ev.get("choices")
        if not isinstance(choices, list) or not choices:
            # Usage-only or metadata chunk — pass straight through
            return self._emit_chunk(ev)

        base_tpl = {k: v for k, v in ev.items() if k not in ("choices", "usage")}
        pre_flush = b""
        need_flush = any(isinstance(c, dict) and c.get("finish_reason") is not None for c in choices)

        new_choices: list[dict[str, Any]] = []
        any_emitted_delta = False

        for ch in choices:
            if not isinstance(ch, dict):
                continue
            cidx = int(ch.get("index", 0))
            fr = ch.get("finish_reason")

            # Legacy /v1/completions streaming
            if "text" in ch and isinstance(ch.get("text"), str) and "delta" not in ch:
                emit_txt = self._append_and_drain(
                    ("comp_text", cidx), ch["text"], base_tpl, f"choices[{cidx}].text"
                )
                if emit_txt or fr is not None:
                    c2 = dict(ch)
                    c2["text"] = emit_txt
                    new_choices.append(c2)
                    any_emitted_delta = True
                continue

            delta = ch.get("delta")
            if not isinstance(delta, dict):
                new_choices.append(ch)
                any_emitted_delta = True
                continue

            new_delta: dict[str, Any] = {}
            for k, v in delta.items():
                if k in ("content", "reasoning_content", "reasoning") and isinstance(v, str) and v:
                    emit = self._append_and_drain(
                        ("choice_field", cidx, k), v, base_tpl, f"choices[{cidx}].delta.{k}"
                    )
                    if emit:
                        new_delta[k] = emit
                elif k == "tool_calls" and isinstance(v, list):
                    new_tcs = []
                    for tc in v:
                        if not isinstance(tc, dict):
                            continue
                        tidx = int(tc.get("index", 0))
                        tc_out = {tk: tv for tk, tv in tc.items() if tk != "function"}
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            fn_out = {fk: fv for fk, fv in fn.items() if fk != "arguments"}
                            arg_piece = fn.get("arguments")
                            if isinstance(arg_piece, str) and arg_piece:
                                emit_arg = self._append_and_drain(
                                    ("tool_arg", cidx, tidx),
                                    arg_piece,
                                    base_tpl,
                                    f"choices[{cidx}].delta.tool_calls[{tidx}].arguments",
                                )
                                if emit_arg:
                                    fn_out["arguments"] = emit_arg
                            if fn_out:
                                tc_out["function"] = fn_out
                        # Emit tc_out if it carries id/type/name or drained arguments
                        if set(tc_out.keys()) - {"index"}:
                            new_tcs.append(tc_out)
                    if new_tcs:
                        new_delta["tool_calls"] = new_tcs
                else:
                    new_delta[k] = v

            if new_delta or fr is not None:
                c2 = dict(ch)
                c2["delta"] = new_delta
                new_choices.append(c2)
                any_emitted_delta = True

        if need_flush:
            pre_flush = b"".join(self._flush_all())

        if not any_emitted_delta and not ev.get("usage"):
            return pre_flush

        out_ev = dict(ev)
        out_ev["choices"] = new_choices
        return pre_flush + self._emit_chunk(out_ev)

    def feed(self, raw_bytes: bytes) -> bytes:
        if not raw_bytes:
            return b""
        self._line_buf += raw_bytes.decode("utf-8", "replace")
        out_parts: list[bytes] = []
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            processed = self._process_line(line)
            if processed:
                out_parts.append(processed)
        return b"".join(out_parts)

    def finish(self) -> bytes:
        out_parts: list[bytes] = []
        if self._line_buf.strip():
            processed = self._process_line(self._line_buf)
            if processed:
                out_parts.append(processed)
        self._line_buf = ""
        out_parts.extend(self._flush_all())
        return b"".join(out_parts)


class RedactingStreamWriter:
    """File-like wrapper around an HTTP response `wfile` that transparently pipes
    SSE bytes through `SSERedactor`."""

    def __init__(self, wfile: BinaryIO, *, model: str = "", path: str = "") -> None:
        self._wfile = wfile
        self.redactor = SSERedactor(model=model, path=path)

    def write(self, data: bytes) -> int:
        out = self.redactor.feed(data)
        if out:
            self._wfile.write(out)
        return len(data)

    def flush(self) -> None:
        self._wfile.flush()

    def finish(self) -> None:
        tail = self.redactor.finish()
        if tail:
            self._wfile.write(tail)
        self._wfile.flush()
