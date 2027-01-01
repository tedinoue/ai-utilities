#!/usr/bin/env python3
"""Unit tests for garble_guard.py.

Run from garble-guard/:
    PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
"""

from __future__ import annotations

import base64
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TESTS_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import garble_guard as gg

with open(os.path.join(TESTS_DIR, "fixtures.json"), encoding="utf-8") as _fh:
    FX = json.load(_fh)


class TestGibberishFixtures(unittest.TestCase):
    """Degenerate token-collapse and replacement-character fixtures must be caught."""

    def test_every_short_gibberish_probe_is_flagged(self) -> None:
        self.assertGreaterEqual(len(FX["probe_gibberish"]), 30)
        missed = [s for s in FX["probe_gibberish"] if not gg.garbled(s)]
        self.assertEqual(missed, [])

    def test_every_long_gibberish_fixture_is_flagged(self) -> None:
        self.assertGreaterEqual(len(FX["long_gibberish"]), 3)
        for s in FX["long_gibberish"]:
            hit = gg.garbled(s)
            self.assertIsNotNone(hit, s[:60])
            assert hit is not None
            self.assertIn("reason", hit)
            self.assertIn("at", hit)
            self.assertIn("sample", hit)
            self.assertLessEqual(len(hit["sample"]), 80)

    def test_gibberish_inside_json_tool_arguments_is_flagged(self) -> None:
        for s in FX["long_gibberish"]:
            args = json.dumps({"file_path": "src/example.py", "content": s}, ensure_ascii=False)
            self.assertIsNotNone(gg.garbled(args), s[:60])
        for s in FX["probe_gibberish"]:
            args = json.dumps({"content": s}, ensure_ascii=False)
            self.assertIsNotNone(gg.garbled(args), s[:60])


class TestRuleAAndRuleBIndependently(unittest.TestCase):
    """Verify Rule (a) and Rule (b) independently, including exact threshold boundaries."""

    def test_pure_fffd_fixtures_trigger_rule_a(self) -> None:
        for s in FX["pure_fffd_gibberish"]:
            hit = gg.garbled(s)
            self.assertIsNotNone(hit, s[:60])
            assert hit is not None
            self.assertIn("replacement characters", hit["reason"])

    def test_pure_repetition_fixtures_trigger_rule_b_without_fffd(self) -> None:
        for s in FX["pure_repetition_gibberish"]:
            self.assertNotIn("\ufffd", s)
            hit = gg.garbled(s)
            self.assertIsNotNone(hit, s[:60])
            assert hit is not None
            self.assertIn("repeating short letter fragments", hit["reason"])

    def test_rule_a_exact_threshold_boundary(self) -> None:
        # 3 / 160 = 1.875% < 2.0% -> clean
        below = ("The quick brown fox jumps over a lazy dog. " * 4)[:157] + "\ufffd" * 3
        self.assertEqual(len(below), 160)
        self.assertIsNone(gg.window_hit(below))

        # 4 / 160 = 2.5% >= 2.0% -> flagged
        above = ("The quick brown fox jumps over a lazy dog. " * 4)[:156] + "\ufffd" * 4
        self.assertEqual(len(above), 160)
        why = gg.window_hit(above)
        self.assertIsNotNone(why)
        assert why is not None
        self.assertIn("replacement characters", why)

        # Exact 2.0% boundary on a 50-char window (1 / 50 = 0.02)
        exact = "a" * 49 + "\ufffd"
        # Ensure Rule (a) fires before Rule (b)
        why_exact = gg.window_hit(exact)
        self.assertIsNotNone(why_exact)
        assert why_exact is not None
        self.assertIn("replacement characters", why_exact)

    def test_window_shorter_than_min_window_always_passes(self) -> None:
        self.assertIsNone(gg.window_hit("\ufffd" * (gg.MIN_WINDOW - 1)))
        self.assertIsNone(gg.window_hit("ly" * 19))
        self.assertIsNone(gg.garbled("\ufffd" * (gg.MIN_WINDOW - 1)))

    def test_rule_b_gates_low_letter_density(self) -> None:
        # 50% letters (< 55% LETTERS_MIN) even with a repeating run -> must pass
        window = "ly" * 40 + " " * 80
        self.assertEqual(len(window), 160)
        self.assertIsNone(gg.window_hit(window))

    def test_rule_b_gates_short_runs_below_run_min(self) -> None:
        # Runs of length 5 (< RUN_MIN = 6) separated by underscores -> 0 qualifying triples
        window = ("lylyd_" * 27)[:160]
        self.assertIsNone(gg.window_hit(window))

    def test_rule_b_gates_insufficient_triples(self) -> None:
        # One 41-letter run has 39 triples (< TRIP_MIN = 40); rest is normal short words
        window = ("ly" * 20 + "l ") + ("cat dog fox pig owl bat rat cow hen bee " * 3)
        window = window[:160]
        self.assertIsNone(gg.window_hit(window))

    def test_rule_b_gates_low_period2_even_with_repeated_pattern(self) -> None:
        # Period-6 cycle "abcdef" has p2 = 0% despite low bigram diversity -> must pass
        window = ("abcdef" * 27)[:160]
        self.assertIsNone(gg.window_hit(window))

    def test_rule_b_gates_high_period2_with_diverse_bigrams(self) -> None:
        # 12 distinct 6-letter alternating runs: p2 = 100% (>= 30%), 48 triples (>= 40),
        # but 24 distinct bigrams so top-5 coverage is 15/60 = 25% (< 50% TOP5_MIN) -> must pass
        pairs = ["ab", "cd", "ef", "gh", "ij", "kl", "mn", "op", "qr", "st", "uv", "wx"]
        window = " ".join(p * 3 for p in pairs)
        self.assertGreaterEqual(len(window), gg.MIN_WINDOW)
        self.assertIsNone(gg.window_hit(window))


class TestCodeAndHardNegatives(unittest.TestCase):
    """Legitimate code, structured data, and multilingual prose must never flag."""

    def check_clean(self, text: str) -> None:
        self.assertIsNone(gg.garbled(text), text[:80])
        st = gg.Stream()
        st.feed(text)
        st.finish()
        self.assertIsNone(st.hit, text[:80])

    def test_code_normal_fixtures_never_flag_at_any_offset(self) -> None:
        self.assertGreaterEqual(len(FX["code_normal"]), 5)
        for item in FX["code_normal"]:
            t = item["text"]
            bad = [
                o
                for o in range(0, max(1, len(t) - gg.MIN_WINDOW))
                if gg.window_hit(t[o : o + gg.WINDOW]) is not None
            ]
            self.assertEqual(bad, [], item["name"])

    def test_normal_samples_never_flag(self) -> None:
        self.assertGreaterEqual(len(FX["normal_samples"]), 15)
        for s in FX["normal_samples"]:
            self.check_clean(s)

    def test_markdown_table(self) -> None:
        table = (
            "| name | value | note |\n|------|-------|------|\n"
            + "| alpha | 1 | first row |\n| beta | 2 | second row |\n" * 12
        )
        self.check_clean(table)

    def test_rulers_and_banners(self) -> None:
        self.check_clean("=" * 300 + "\n" + "-" * 300 + "\n# " + "=" * 78 + "\n" * 3 + "*" * 200)

    def test_base64_blob(self) -> None:
        self.check_clean(base64.b64encode(random.Random(7).randbytes(900)).decode())

    def test_hex_dump(self) -> None:
        dump = "\n".join(
            f"{i * 16:08x}  " + " ".join(f"{(i * 7 + j) % 256:02x}" for j in range(16))
            for i in range(30)
        )
        self.check_clean(dump)

    def test_repeated_code_lines(self) -> None:
        self.check_clean(
            "    self.assertEqual(result, expected)\n" * 20
            + "def test_alpha():\n    pass\n" * 10
        )

    def test_long_numeric_list(self) -> None:
        self.check_clean(", ".join(str(i * i) for i in range(200)))

    def test_json_with_repeated_keys(self) -> None:
        self.check_clean(
            json.dumps([{"name": f"item{i}", "value": i, "enabled": True} for i in range(40)])
        )

    def test_long_urls_with_query_params(self) -> None:
        url = (
            "https://api.example.com/v1/resources/items?"
            + "&".join(f"param_{i}=value_{i}_alpha" for i in range(30))
        )
        self.check_clean(url)

    def test_ellipsis_laughter_and_filler(self) -> None:
        self.check_clean("Well" + "." * 120 + " hmm " + "ha " * 80 + "so, " * 40)

    def test_unicode_multilingual_text(self) -> None:
        text = (
            "日本語のテキストです。これはテストです。" * 20
            + "Привет, мир! Это тест. " * 15
            + "Καλημέρα κόσμε, αυτό είναι ένα τεστ. " * 10
            + "مرحبا بالعالم هذا اختبار بسيط. " * 10
            + "안녕하세요 테스트 문장입니다. " * 10
        )
        self.check_clean(text)


class TestStreamingAndBatchParity(unittest.TestCase):
    """Stream must agree exactly with garbled() across chunk sizes and stay O(WINDOW) memory."""

    def test_gibberish_is_caught_within_first_400_chars(self) -> None:
        g = FX["long_gibberish"][0]
        stream = gg.Stream()
        hit = None
        for i in range(0, len(g), 32):
            hit = stream.feed(g[i : i + 32])
            if hit is not None:
                self.assertLessEqual(i + 32, 400)
                break
        self.assertIsNotNone(hit)
        self.assertEqual(stream.feed("more text after hit"), hit)
        self.assertEqual(stream.finish(), hit)

    def test_exact_parity_across_chunk_sizes_and_empty_chunks(self) -> None:
        samples = (
            FX["normal_samples"]
            + FX["long_gibberish"]
            + FX["pure_repetition_gibberish"]
            + FX["pure_fffd_gibberish"]
            + ["prefix " * 30 + FX["long_gibberish"][0]]
        )
        for chunk_size in (1, 7, 32, 50, 160, 500):
            for text in samples:
                expected = gg.garbled(text)
                stream = gg.Stream()
                for i in range(0, len(text), chunk_size):
                    stream.feed("")
                    stream.feed(text[i : i + chunk_size])
                actual = stream.finish()
                self.assertEqual(actual, expected, f"chunk_size={chunk_size}, text={text[:40]!r}")

    def test_short_gibberish_judged_at_finish(self) -> None:
        stream = gg.Stream()
        self.assertIsNone(stream.feed("lylydydyappalyly\ufffd\ufffdlydy"))
        self.assertIsNone(stream.feed("dydyappaly\ufffd\ufffdlylyappa"))
        hit = stream.finish()
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit["at"], 0)

    def test_stream_memory_stays_bounded(self) -> None:
        stream = gg.Stream()
        chunk = "The quick brown fox jumps over the lazy dog. " * 20
        for _ in range(60):
            self.assertIsNone(stream.feed(chunk))
            self.assertLess(len(stream._buf), gg.WINDOW)
        self.assertIsNone(stream.finish())

    def test_garbled_start_offset_and_validation(self) -> None:
        text = FX["long_gibberish"][0][:200] + " " + ("Normal English sentence for testing. " * 12)
        self.assertIsNotNone(gg.garbled(text, start=0))
        self.assertIsNone(gg.garbled(text, start=201))
        with self.assertRaises(ValueError):
            gg.garbled("hello", start=-1)


class TestCLI(unittest.TestCase):
    """Verify CLI exit codes, JSON output, streaming flag, and invalid UTF-8 handling."""

    SCRIPT = os.path.join(ROOT_DIR, "garble_guard.py")

    def run_cli(self, args: list[str], stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [sys.executable, self.SCRIPT, *args],
            input=stdin_bytes,
            capture_output=True,
            check=False,
        )

    def test_cli_clean_stdin_exits_0(self) -> None:
        res = self.run_cli(["--json"], b"This is completely normal technical prose. " * 10)
        self.assertEqual(res.returncode, 0, res.stderr)
        payload = json.loads(res.stdout.decode("utf-8"))
        self.assertFalse(payload["garbled"])
        self.assertIsNone(payload["hit"])

    def test_cli_garbled_stdin_exits_1(self) -> None:
        res = self.run_cli(["--json"], FX["pure_repetition_gibberish"][0].encode("utf-8"))
        self.assertEqual(res.returncode, 1, res.stderr)
        payload = json.loads(res.stdout.decode("utf-8"))
        self.assertTrue(payload["garbled"])
        self.assertIn("repeating short letter fragments", payload["hit"]["reason"])

    def test_cli_invalid_utf8_bytes_detected_as_fffd(self) -> None:
        corrupt = b"Normal prefix text before corruption: " + b"\xff\xfe\xff\xfe" * 5 + b" trailing text."
        res = self.run_cli(["--json"], corrupt)
        self.assertEqual(res.returncode, 1, res.stderr)
        payload = json.loads(res.stdout.decode("utf-8"))
        self.assertTrue(payload["garbled"])
        self.assertIn("replacement characters", payload["hit"]["reason"])

    def test_cli_file_and_stream_mode(self) -> None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write("Normal preamble. " * 20 + FX["long_gibberish"][0])
            path = tf.name
        try:
            res = self.run_cli([path, "--stream", "--chunk-size", "64", "--json"])
            self.assertEqual(res.returncode, 1, res.stderr)
            payload = json.loads(res.stdout.decode("utf-8"))
            self.assertTrue(payload["garbled"])
            self.assertGreater(payload["hit"]["at"], 0)
        finally:
            os.unlink(path)

    def test_cli_missing_file_exits_2(self) -> None:
        res = self.run_cli(["/nonexistent/path/garble_guard_missing.txt"])
        self.assertEqual(res.returncode, 2)


class TestPerformance(unittest.TestCase):
    def test_one_megabyte_scans_fast(self) -> None:
        text = ("The quick brown fox jumps over the lazy dog. " * 25000)[:1_000_000]
        t0 = time.monotonic()
        self.assertIsNone(gg.garbled(text))
        dt = time.monotonic() - t0
        self.assertLess(dt, 8.0, f"1 MB scan took {dt:.2f}s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
