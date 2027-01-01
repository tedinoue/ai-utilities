#!/usr/bin/env python3
"""garble_guard.py — deterministic streaming & batch detector for degenerate LLM output.

Pure Python 3.10+ standard library; zero third-party dependencies.

Detects two structural signatures of degenerate generation on sliding 160-character
windows (stride 80, minimum 40 characters):
  (a) Replacement-character flood: U+FFFD is at least 2% of the window.
  (b) Subword fragment collapse: the window is letter-heavy (>= 55% alphabetic)
      AND, counted strictly inside contiguous alphabetic runs of length >= 6
      (excluding spaces, punctuation, digits, and short/underscore-delimited
      identifiers), there are at least 40 letter triples, at least 30% satisfy
      w[i] == w[i - 2] (period-2 repetition), and the 5 most frequent letter
      bigrams account for at least 50% of all bigrams in those runs.

Library usage:
    import garble_guard as gg

    hit = gg.garbled(text)          # None, or {"reason", "at", "sample"}

    stream = gg.Stream()            # O(WINDOW) memory streaming detector
    for chunk in chunks:
        hit = stream.feed(chunk)
        if hit:
            break
    hit = stream.finish()

CLI usage:
    python3 garble_guard.py [FILE] [--stream] [--json] [--start N]
    Exit codes: 0 = clean, 1 = garbled, 2 = usage / I/O error.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from typing import Any

WINDOW: int = 160
STRIDE: int = 80
MIN_WINDOW: int = 40
FFD_MIN: float = 0.02       # U+FFFD share of the window
LETTERS_MIN: float = 0.55   # Rule (b) requires a letter-heavy window
RUN_MIN: int = 6            # Rule (b) counts only alphabetic runs of at least this length
TRIP_MIN: int = 40          # Minimum letter triples inside qualifying runs
P2_MIN: float = 0.30        # Minimum share of triples with w[i] == w[i - 2]
TOP5_MIN: float = 0.50      # Minimum share of bigrams covered by the 5 commonest pairs

LETTER_RUN: re.Pattern[str] = re.compile(r"[^\W\d_]+")
REPLACEMENT_CHAR: str = "\ufffd"


def window_hit(w: str) -> str | None:
    """Return a human-readable reason if window `w` is degenerate, else None.

    Windows shorter than `MIN_WINDOW` characters always return None.
    """
    n = len(w)
    if n < MIN_WINDOW:
        return None

    ffd = w.count(REPLACEMENT_CHAR) / n
    if ffd >= FFD_MIN:
        return f"replacement characters {100 * ffd:.1f}% of the window"

    letters = sum(1 for ch in w if ch.isalpha()) / n
    if letters < LETTERS_MIN:
        return None

    runs = [m for m in LETTER_RUN.finditer(w) if m.end() - m.start() >= RUN_MIN]
    trip = [i for m in runs for i in range(m.start() + 2, m.end())]
    if len(trip) < TRIP_MIN:
        return None

    p2 = sum(1 for i in trip if w[i] == w[i - 2]) / len(trip)
    if p2 < P2_MIN:
        return None

    bg = collections.Counter(
        w[i : i + 2] for m in runs for i in range(m.start(), m.end() - 1)
    )
    top5 = sum(c for _, c in bg.most_common(5)) / sum(bg.values())
    if top5 >= TOP5_MIN:
        return (
            f"repeating short letter fragments "
            f"(period-2 {100 * p2:.0f}%, top-5 letter pairs {100 * top5:.0f}%)"
        )
    return None


def garbled(text: str, start: int = 0) -> dict[str, Any] | None:
    """Scan `text` starting at `start` and return the first degenerate window, or None.

    Evaluates windows at offsets `start`, `start + STRIDE`, ... up to the last
    complete `WINDOW`-character window (a slice shorter than `WINDOW` is judged
    once as a single window if it is at least `MIN_WINDOW` characters).

    Returns None when clean, or `{"reason": str, "at": int, "sample": str}`.
    """
    if start < 0:
        raise ValueError("start must be >= 0")
    n = len(text)
    for st in range(start, max(start + 1, n - WINDOW + 1), STRIDE):
        why = window_hit(text[st : st + WINDOW])
        if why:
            return {"reason": why, "at": st, "sample": text[st : st + 80]}
    return None


class Stream:
    """Incremental, bounded-memory detector for streaming LLM output.

    Feed chunks in order via `feed(piece)` and call `finish()` when the stream
    ends. Judges the exact same windows as `garbled(full_text)` while retaining
    only `O(WINDOW + len(piece))` characters in memory.

    Once a hit is detected, it is sticky: subsequent `feed()` and `finish()`
    calls immediately return the same hit dictionary without further scanning.
    """

    def __init__(self) -> None:
        self._buf: str = ""
        self.pos: int = 0
        self._judged_any: bool = False
        self.hit: dict[str, Any] | None = None

    def feed(self, piece: str) -> dict[str, Any] | None:
        """Append `piece` and evaluate any newly completed `WINDOW`-char windows."""
        if self.hit is not None:
            return self.hit
        if not piece:
            return None
        self._buf += piece
        while len(self._buf) >= WINDOW:
            self._judged_any = True
            why = window_hit(self._buf[:WINDOW])
            if why:
                self.hit = {"reason": why, "at": self.pos, "sample": self._buf[:80]}
                return self.hit
            self._buf = self._buf[STRIDE:]
            self.pos += STRIDE
        return None

    def finish(self) -> dict[str, Any] | None:
        """Finalize the stream. Evaluates short (< WINDOW) streams whole."""
        if self.hit is not None:
            return self.hit
        if not self._judged_any:
            why = window_hit(self._buf)
            if why:
                self.hit = {"reason": why, "at": 0, "sample": self._buf[:80]}
        return self.hit


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="garble_guard.py",
        description="Deterministic detector for degenerate LLM token-collapse and U+FFFD output.",
    )
    parser.add_argument(
        "file",
        nargs="?",
        default="-",
        help="Path to text file to scan, or '-' for stdin (default: stdin).",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Scan incrementally using Stream instead of reading all input into memory.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4096,
        help="Chunk size in characters for --stream mode (default: 4096).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Character offset to begin scanning (batch mode only, default: 0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.chunk_size <= 0:
        print("garble_guard: --chunk-size must be > 0", file=sys.stderr)
        return 2
    if args.start < 0:
        print("garble_guard: --start must be >= 0", file=sys.stderr)
        return 2
    if args.stream and args.start != 0:
        print("garble_guard: --start cannot be combined with --stream", file=sys.stderr)
        return 2

    try:
        if args.file == "-":
            if hasattr(sys.stdin, "buffer"):
                raw_stream = sys.stdin.buffer
                if args.stream:
                    detector = Stream()
                    hit = None
                    while True:
                        raw = raw_stream.read(args.chunk_size)
                        if not raw:
                            break
                        hit = detector.feed(raw.decode("utf-8", errors="replace"))
                        if hit is not None:
                            break
                    if hit is None:
                        hit = detector.finish()
                else:
                    text = raw_stream.read().decode("utf-8", errors="replace")
                    hit = garbled(text, start=args.start)
            else:
                text = sys.stdin.read()
                if args.stream:
                    detector = Stream()
                    hit = None
                    for i in range(0, len(text), args.chunk_size):
                        hit = detector.feed(text[i : i + args.chunk_size])
                        if hit is not None:
                            break
                    if hit is None:
                        hit = detector.finish()
                else:
                    hit = garbled(text, start=args.start)
        else:
            with open(args.file, "r", encoding="utf-8", errors="replace") as fh:
                if args.stream:
                    detector = Stream()
                    hit = None
                    while True:
                        chunk = fh.read(args.chunk_size)
                        if not chunk:
                            break
                        hit = detector.feed(chunk)
                        if hit is not None:
                            break
                    if hit is None:
                        hit = detector.finish()
                else:
                    hit = garbled(fh.read(), start=args.start)
    except OSError as exc:
        print(f"garble_guard: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({"garbled": hit is not None, "hit": hit}, ensure_ascii=False))
    elif hit is not None:
        print(f"GARBLED at char {hit['at']}: {hit['reason']}")
        print(f"Sample: {hit['sample']!r}")
    else:
        print("OK")

    return 1 if hit is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
