#!/usr/bin/env python3
"""Deterministic verbatim quote verifier for local research agents.

Pure Python standard library (Python 3.9+). Extracts double-quoted passages
(>= 6 words by default) from a Markdown report and checks normalized substring
containment against every source fetched during the research session.

Design goals:
- Zero third-party dependencies, zero LLM calls, <5 ms on typical reports.
- Normalizes typography and whitespace only (smart quotes, typographic dashes,
  collapsed whitespace, case-folding) — never alters words or digits, so
  paraphrases and transposed numbers always surface as unmatched.
- Returns per-quote source attribution (`matches`) alongside the complete list
  of checked sources (`sources_checked`), immediately distinguishing retrieval
  misses from model misquotes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_MIN_WORDS = 6
DEFAULT_MIN_CHARS = 25
DEFAULT_MAX_CHARS = 800
DEFAULT_MAX_MATCHES = 30
DEFAULT_MAX_UNMATCHED = 10
DEFAULT_PREVIEW_CHARS = 120

_TRANSLATE_TABLE = str.maketrans(
    {
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2015": "-",  # horizontal bar
        "\u2212": "-",  # minus sign
    }
)
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize smart quotes, typographic dashes, whitespace, and case.

    Preserves every word, digit, and ordinary punctuation mark so genuine
    misquotes or transposed numbers fail verification.
    """
    if not text:
        return ""
    folded = text.translate(_TRANSLATE_TABLE)
    return _WS_RE.sub(" ", folded).strip().lower()


def extract_quotes(
    report_md: str,
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    min_chars: int = DEFAULT_MIN_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[str]:
    """Extract candidate single-line double-quoted passages from Markdown.

    Matches both straight (`"..."`) and curly (`“...”`) double quotes without
    spanning newlines, filtering to passages meeting `min_chars`, `max_chars`,
    and `min_words`.
    """
    if not report_md:
        return []
    pattern = re.compile(
        rf'["\u201c]([^"\u201c\u201d\n]{{{int(min_chars)},{int(max_chars)}}})["\u201d]'
    )
    out: list[str] = []
    for raw in pattern.findall(report_md):
        candidate = raw.strip()
        if len(candidate.split()) >= min_words:
            out.append(candidate)
    return out


def _truncate_preview(quote: str, preview_chars: int) -> str:
    if len(quote) <= preview_chars:
        return quote
    return quote[:preview_chars] + "..."


def _iter_sources(
    fetched_pages: Mapping[str, str] | Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    if isinstance(fetched_pages, Mapping):
        return [(str(src), str(body)) for src, body in fetched_pages.items()]
    return [(str(src), str(body)) for src, body in fetched_pages]


def _verify_against_normalized(
    report_md: str,
    norm_sources: Sequence[tuple[str, str]],
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    min_chars: int = DEFAULT_MIN_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_matches: int | None = DEFAULT_MAX_MATCHES,
    max_unmatched: int | None = DEFAULT_MAX_UNMATCHED,
    preview_chars: int = DEFAULT_PREVIEW_CHARS,
) -> dict[str, Any]:
    sources_checked = list(dict.fromkeys(src for src, _ in norm_sources))
    if not norm_sources or not report_md:
        return {
            "checked": 0,
            "matched": 0,
            "matches": [],
            "unmatched": [],
            "sources_checked": sources_checked,
        }

    candidates = extract_quotes(
        report_md,
        min_words=min_words,
        min_chars=min_chars,
        max_chars=max_chars,
    )
    if not candidates:
        return {
            "checked": 0,
            "matched": 0,
            "matches": [],
            "unmatched": [],
            "sources_checked": sources_checked,
        }

    seen: set[str] = set()
    matches: list[dict[str, Any]] = []
    unmatched: list[str] = []
    matched = 0

    for quote in candidates:
        nq = normalize_text(quote)
        if not nq or nq in seen:
            continue
        seen.add(nq)
        preview = _truncate_preview(quote, preview_chars)
        hit_sources = list(
            dict.fromkeys(src for src, body in norm_sources if nq in body)
        )
        if hit_sources:
            matched += 1
            if max_matches is None or len(matches) < max_matches:
                matches.append({"quote": preview, "sources": hit_sources})
        else:
            if max_unmatched is None or len(unmatched) < max_unmatched:
                unmatched.append(preview)

    return {
        "checked": len(seen),
        "matched": matched,
        "matches": matches,
        "unmatched": unmatched,
        "sources_checked": sources_checked,
    }


def quote_check(
    report_md: str,
    fetched_pages: Mapping[str, str] | Sequence[tuple[str, str]],
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    min_chars: int = DEFAULT_MIN_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_matches: int | None = DEFAULT_MAX_MATCHES,
    max_unmatched: int | None = DEFAULT_MAX_UNMATCHED,
    preview_chars: int = DEFAULT_PREVIEW_CHARS,
) -> dict[str, Any]:
    """Verify verbatim quotes in `report_md` against `fetched_pages`.

    Args:
        report_md: Markdown text of the report to audit.
        fetched_pages: Either a `{source_url_or_label: raw_text}` mapping or a
            sequence of `(source_url_or_label, raw_text)` pairs collected
            during the research session.
        min_words: Minimum whitespace-separated words for a quote to be checked.
        min_chars: Minimum character length inside quotes.
        max_chars: Maximum character length inside quotes.
        max_matches: Cap on entries in the returned `matches` list (`None` for
            unlimited). `matched` always reflects the full count.
        max_unmatched: Cap on entries in the returned `unmatched` list (`None`
            for unlimited). `checked - matched` always reflects the full count.
        preview_chars: Maximum characters stored per quote preview.

    Returns:
        Dict with keys `checked`, `matched`, `matches`, `unmatched`, and
        `sources_checked`.
    """
    norm_sources = [
        (src, normalize_text(body)) for src, body in _iter_sources(fetched_pages)
    ]
    return _verify_against_normalized(
        report_md,
        norm_sources,
        min_words=min_words,
        min_chars=min_chars,
        max_chars=max_chars,
        max_matches=max_matches,
        max_unmatched=max_unmatched,
        preview_chars=preview_chars,
    )


class QuoteChecker:
    """Stateful per-session quote verifier that normalizes sources once on ingest.

    Intended for tool dispatchers: call `add_source(url, raw_text)` inside
    `web_fetch` (and optionally `web_search`), then call `check(report_md)`
    inside `write_report`.
    """

    def __init__(
        self,
        *,
        min_words: int = DEFAULT_MIN_WORDS,
        min_chars: int = DEFAULT_MIN_CHARS,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_matches: int | None = DEFAULT_MAX_MATCHES,
        max_unmatched: int | None = DEFAULT_MAX_UNMATCHED,
        preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> None:
        self.min_words = min_words
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_matches = max_matches
        self.max_unmatched = max_unmatched
        self.preview_chars = preview_chars
        self._sources: list[tuple[str, str]] = []

    def add_source(self, source: str, raw_text: str) -> None:
        """Index one fetched page or search output under `source`."""
        self._sources.append((str(source), normalize_text(str(raw_text))))

    @property
    def sources_checked(self) -> list[str]:
        """Deduplicated source labels in insertion order."""
        return list(dict.fromkeys(src for src, _ in self._sources))

    def check(self, report_md: str) -> dict[str, Any]:
        """Run deterministic quote verification on `report_md`."""
        return _verify_against_normalized(
            report_md,
            self._sources,
            min_words=self.min_words,
            min_chars=self.min_chars,
            max_chars=self.max_chars,
            max_matches=self.max_matches,
            max_unmatched=self.max_unmatched,
            preview_chars=self.preview_chars,
        )


def _parse_source_arg(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, path_str = spec.split("=", 1)
        return label, Path(path_str)
    p = Path(spec)
    return str(p), p


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically verify verbatim quotes in a Markdown report against fetched source files."
    )
    parser.add_argument(
        "--report",
        required=True,
        help="Path to the Markdown report file to check.",
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="[LABEL=]PATH",
        help="Fetched source text file (repeatable). Optionally prefix with 'URL_OR_LABEL='.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=DEFAULT_MIN_WORDS,
        help=f"Minimum words per checked quote (default {DEFAULT_MIN_WORDS}).",
    )
    args = parser.parse_args(argv)

    report_md = Path(args.report).read_text(encoding="utf-8")
    sources: list[tuple[str, str]] = []
    for spec in args.source:
        label, path = _parse_source_arg(spec)
        sources.append((label, path.read_text(encoding="utf-8")))

    result = quote_check(report_md, sources, min_words=args.min_words)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["matched"] == result["checked"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
