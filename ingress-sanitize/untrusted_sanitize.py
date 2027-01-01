#!/usr/bin/env python3
"""untrusted_sanitize.py — Thin Python bridge to the Go `ingress-sanitize` binary.

Calls the compiled Go binary (or an optional loopback HTTP daemon when
`INGRESS_SANITIZE_URL` is set), falling back to an identical pure-Python
implementation if the Go binary has not been built on the host.

Strips invisible Unicode control/tag codepoints and hidden HTML/CSS comments or
elements purely by codepoint range and markup structure; never inspects prose
semantics.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
from typing import Any

GO_BIN = os.path.expanduser(os.environ.get("INGRESS_SANITIZE_BIN", "~/.local/bin/ingress-sanitize"))
DAEMON_URL = os.environ.get("INGRESS_SANITIZE_URL", "").strip().rstrip("/")

_RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_RE_HIDDEN_BLOCK = re.compile(r"<(script|style|noscript|template)\b[^>]*>.*?</(?:script|style|noscript|template)>", re.I | re.S)
_RE_HIDDEN_ELEM = re.compile(
    r"<([a-z][a-z0-9]*)\b[^>]*\bstyle\s*=\s*[\"'][^\"']*(?:display\s*:\s*none|visibility\s*:\s*hidden|"
    r"opacity\s*:\s*0(?:[^0-9.]|$)|font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:[^0-9.]|$))[^\"']*[\"'][^>]*>.*?</[a-z][a-z0-9]*>",
    re.I | re.S,
)
_ZW_SET = frozenset({
    0x200B, 0x200E, 0x200F, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064,
    0x00AD, 0x034F, 0x061C, 0x180E,
})


def _sanitize_python(text: str, *, html: bool = False, source: str = "", prepend_banner: bool = True) -> dict[str, Any]:
    counts = {"unicode_tags": 0, "variation_selectors": 0, "zero_width": 0, "bidi_controls": 0, "hidden_html": 0}
    work = text
    if html:
        for rx in (_RE_HTML_COMMENT, _RE_HIDDEN_BLOCK, _RE_HIDDEN_ELEM):
            work, n = rx.subn("", work)
            counts["hidden_html"] += n
    out_chars: list[str] = []
    for idx, ch in enumerate(work):
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F:
            counts["unicode_tags"] += 1
        elif 0xE0100 <= cp <= 0xE01EF:
            counts["variation_selectors"] += 1
        elif (0x202A <= cp <= 0x202E) or (0x2066 <= cp <= 0x2069):
            counts["bidi_controls"] += 1
        elif cp in _ZW_SET or (0x206A <= cp <= 0x206F) or (cp == 0xFEFF and idx > 0):
            counts["zero_width"] += 1
        else:
            out_chars.append(ch)
    cleaned = "".join(out_chars)
    total = sum(counts.values())
    flagged = (
        counts["unicode_tags"] >= 8
        or counts["variation_selectors"] >= 8
        or counts["bidi_controls"] >= 4
        or counts["zero_width"] >= 20
    )
    warning = ""
    if flagged:
        parts = [f"{v} {k}" for k, v in counts.items() if v > 0]
        warning = (
            f"[SANITIZER WARNING: stripped {total} invisible/hidden items ({', '.join(parts)}) "
            f"from {source or 'untrusted input'} — possible prompt injection]"
        )
        if prepend_banner:
            cleaned = warning + "\n\n" + cleaned
    return {
        "text": cleaned,
        "flagged": flagged,
        "total_stripped": total,
        "counts": counts,
        "warning": warning,
        "source": source,
    }


def sanitize(text: str, *, html: bool = False, source: str = "", prepend_banner: bool = True) -> dict[str, Any]:
    if not isinstance(text, str) or not text:
        return {"text": text or "", "flagged": False, "total_stripped": 0, "counts": {}, "warning": "", "source": source}

    if DAEMON_URL:
        try:
            req = urllib.request.Request(
                f"{DAEMON_URL}/sanitize",
                data=json.dumps({
                    "text": text,
                    "html": html,
                    "source": source,
                    "prepend_banner": prepend_banner,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            pass

    if os.path.isfile(GO_BIN) and os.access(GO_BIN, os.X_OK):
        cmd = [GO_BIN, "--json"]
        if html:
            cmd.append("--html")
        if source:
            cmd.extend(["--source", source])
        if not prepend_banner:
            cmd.append("--no-banner")
        try:
            p = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=15)
            if p.returncode == 0 and p.stdout.strip():
                return json.loads(p.stdout)
        except Exception:
            pass

    return _sanitize_python(text, html=html, source=source, prepend_banner=prepend_banner)


def sanitize_text(text: str, *, html: bool = False, source: str = "", prepend_banner: bool = True) -> str:
    return sanitize(text, html=html, source=source, prepend_banner=prepend_banner)["text"]
