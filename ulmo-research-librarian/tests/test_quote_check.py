"""Unit tests for quote_check.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quote_check import QuoteChecker, extract_quotes, main, normalize_text, quote_check


class TestNormalizeAndExtract(unittest.TestCase):
    def test_normalize_smart_quotes_dashes_and_whitespace(self) -> None:
        raw = "  “Cite\u2013Before\u2014You   Speak”\n\tand\t‘single’  25\u221230  "
        self.assertEqual(
            normalize_text(raw),
            '"cite-before-you speak" and \'single\' 25-30',
        )

    def test_normalize_preserves_digits_and_words(self) -> None:
        self.assertNotEqual(
            normalize_text("claim grounding rose from 83.86% to 95.46%"),
            normalize_text("claim grounding rose from 83.86% to 95.64%"),
        )

    def test_extract_quotes_filters_short_and_multiline(self) -> None:
        md = (
            'Short quote: "only five words in here".\n'
            'Exact six words: "this passage has exactly six words right here".\n'
            'Curly quotes: \u201cReal-world claim grounding rose from 83.86% to 95.46%.\u201d\n'
            'Broken across lines: "first line starts a quote\n'
            'and second line closes it with plenty of words".\n'
        )
        quotes = extract_quotes(md)
        self.assertEqual(
            quotes,
            [
                "this passage has exactly six words right here",
                "Real-world claim grounding rose from 83.86% to 95.46%.",
            ],
        )


class TestQuoteCheck(unittest.TestCase):
    def test_exact_and_normalized_matches_with_source_attribution(self) -> None:
        pages = {
            "https://example.org/paper-a": (
                "In Table 2, real-world claim grounding rose from 83.86% to 95.46% "
                "when citations were generated inline.\n"
                "The model's \u201czero\u2013shot\u201d baseline scored 56.3 macro-F1."
            ),
            "https://example.org/paper-b": (
                "FaithLens 8B achieved 86.4 macro-F1 compared with 56.3 for the untuned model."
            ),
        }
        report = (
            '1. "Real-world claim grounding rose from 83.86% to 95.46% when citations were generated inline."\n'
            '2. \u201cFaithLens 8B achieved 86.4 macro-F1 compared with 56.3 for the untuned model.\u201d\n'
        )
        res = quote_check(report, pages)
        self.assertEqual(res["checked"], 2)
        self.assertEqual(res["matched"], 2)
        self.assertEqual(res["unmatched"], [])
        self.assertEqual(
            res["sources_checked"],
            ["https://example.org/paper-a", "https://example.org/paper-b"],
        )
        self.assertEqual(res["matches"][0]["sources"], ["https://example.org/paper-a"])
        self.assertEqual(res["matches"][1]["sources"], ["https://example.org/paper-b"])

    def test_detects_paraphrase_and_transposed_digits(self) -> None:
        pages = {
            "https://example.org/spec": (
                "The benchmark measured 24 checkable claims across two independent blind judges."
            )
        }
        report = (
            'Accurate: "The benchmark measured 24 checkable claims across two independent blind judges."\n'
            'Transposed: "The benchmark measured 42 checkable claims across two independent blind judges."\n'
            'Paraphrased: "Two blind judges evaluated twenty-four checkable claims in the benchmark."\n'
        )
        res = quote_check(report, pages)
        self.assertEqual(res["checked"], 3)
        self.assertEqual(res["matched"], 1)
        self.assertEqual(len(res["unmatched"]), 2)
        self.assertIn("42 checkable claims", res["unmatched"][0])
        self.assertIn("twenty-four checkable claims", res["unmatched"][1])

    def test_deduplicates_quotes_and_preserves_multi_source_hits(self) -> None:
        shared = "All three clinical trials were verified verbatim against the primary registry."
        pages = [
            ("https://example.org/mirror-1", shared),
            ("https://example.org/mirror-2", f"Intro text. {shared} Closing text."),
            ("https://example.org/mirror-1", "Duplicate source entry."),
        ]
        report = f'First: "{shared}"\nRepeated with case change: "{shared.upper()}"\n'
        res = quote_check(report, pages)
        self.assertEqual(res["checked"], 1)
        self.assertEqual(res["matched"], 1)
        self.assertEqual(
            res["matches"][0]["sources"],
            ["https://example.org/mirror-1", "https://example.org/mirror-2"],
        )
        self.assertEqual(
            res["sources_checked"],
            ["https://example.org/mirror-1", "https://example.org/mirror-2"],
        )

    def test_empty_inputs_return_structured_zero_result(self) -> None:
        res_no_pages = quote_check(
            '"A long enough quoted passage with more than six words."', {}
        )
        self.assertEqual(
            res_no_pages,
            {
                "checked": 0,
                "matched": 0,
                "matches": [],
                "unmatched": [],
                "sources_checked": [],
            },
        )

        res_no_quotes = quote_check(
            "Plain report with no double quotes at all.",
            {"https://example.org/a": "Some source text."},
        )
        self.assertEqual(res_no_quotes["checked"], 0)
        self.assertEqual(res_no_quotes["matched"], 0)
        self.assertEqual(res_no_quotes["sources_checked"], ["https://example.org/a"])

    def test_caps_preserve_exact_counts_and_preview_truncation(self) -> None:
        long_quote = (
            "This is a deliberately very long verbatim passage spanning well beyond "
            "one hundred and twenty characters so that preview truncation appends an ellipsis."
        )
        miss_quotes = [
            f'"Unmatched fabricated passage number {i} that never appeared in any fetched document."'
            for i in range(15)
        ]
        report = f'"{long_quote}"\n' + "\n".join(miss_quotes)
        res = quote_check(
            report,
            {"https://example.org/doc": long_quote},
            max_unmatched=10,
            preview_chars=120,
        )
        self.assertEqual(res["checked"], 16)
        self.assertEqual(res["matched"], 1)
        self.assertEqual(len(res["unmatched"]), 10)
        self.assertTrue(res["matches"][0]["quote"].endswith("..."))
        self.assertEqual(len(res["matches"][0]["quote"]), 123)

    def test_stateful_quote_checker_and_repair_loop(self) -> None:
        checker = QuoteChecker()
        checker.add_source(
            "https://example.org/a",
            "Streaming turns reset the socket inactivity timer whenever tokens arrive.",
        )
        draft1 = 'Draft: "Streaming turns reset the wall-clock timeout whenever tokens arrive."'
        r1 = checker.check(draft1)
        self.assertEqual(r1["checked"], 1)
        self.assertEqual(r1["matched"], 0)
        self.assertEqual(len(r1["unmatched"]), 1)

        draft2 = 'Repaired: "Streaming turns reset the socket inactivity timer whenever tokens arrive."'
        r2 = checker.check(draft2)
        self.assertEqual(r2["checked"], 1)
        self.assertEqual(r2["matched"], 1)
        self.assertEqual(r2["unmatched"], [])
        self.assertEqual(checker.sources_checked, ["https://example.org/a"])

    def test_cli_exit_codes_and_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "source.txt"
            src.write_text(
                "Deterministic quote verification runs locally in under five milliseconds.",
                encoding="utf-8",
            )
            good = td / "good.md"
            good.write_text(
                'Result: "Deterministic quote verification runs locally in under five milliseconds."',
                encoding="utf-8",
            )
            bad = td / "bad.md"
            bad.write_text(
                'Result: "Deterministic quote verification runs in the cloud in fifty seconds."',
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = main(["--report", str(good), "--source", f"https://example.org/src={src}"])
            self.assertEqual(rc_ok, 0)
            out_ok = json.loads(buf.getvalue())
            self.assertEqual(out_ok["matched"], 1)
            self.assertEqual(out_ok["matches"][0]["sources"], ["https://example.org/src"])

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_bad = main(["--report", str(bad), "--source", str(src)])
            self.assertEqual(rc_bad, 1)
            out_bad = json.loads(buf2.getvalue())
            self.assertEqual(out_bad["matched"], 0)
            self.assertEqual(len(out_bad["unmatched"]), 1)


if __name__ == "__main__":
    unittest.main()
