#!/usr/bin/env python3
"""Offline unit tests for paper-verify (paper_api + verify_identifiers).

All HTTP traffic is mocked via ``unittest.mock`` — zero live network calls.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

# Ensure the package root is importable regardless of working directory.
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import paper_api  # noqa: E402
import verify_identifiers as vi  # noqa: E402


# ── Mock HTTP response helpers ────────────────────────────────────────

class _FakeHTTPResponse:
    """Minimal context-manager stand-in for urllib.request.urlopen responses."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _json_response(payload: dict) -> _FakeHTTPResponse:
    return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))


def _xml_response(xml_str: str) -> _FakeHTTPResponse:
    return _FakeHTTPResponse(xml_str.encode("utf-8"))


def _http_error(code: int, reason: str, url: str = "https://example.org/") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg=reason,
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b""),
    )


# ── Sample payloads ───────────────────────────────────────────────────

ARXIV_VALID_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2308.08708v2</id>
    <published>2023-08-17T17:00:00Z</published>
    <updated>2024-02-10T12:00:00Z</updated>
    <title>Consciousness in Artificial Intelligence:
      Insights from the Science of Consciousness</title>
    <summary>We examine computational theories
      of consciousness and derive indicator properties.</summary>
    <author><name>Patrick Butlin</name></author>
    <author><name>Robert Long</name></author>
    <arxiv:doi>10.1016/j.tics.2024.01.001</arxiv:doi>
  </entry>
</feed>
"""

ARXIV_ERROR_TITLE_LEGIT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-02T00:00:00Z</published>
    <title>Error Bounds for Stochastic Gradient Descent</title>
    <summary>Tight non-asymptotic bounds.</summary>
    <author><name>Ada Lovelace</name></author>
  </entry>
</feed>
"""

ARXIV_API_ERROR_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_9999.99999</id>
    <title>Error</title>
    <summary>incorrect id format</summary>
  </entry>
</feed>
"""

ARXIV_EMPTY_FEED_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
</feed>
"""

PUBMED_EFETCH_XML = """<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>25844066</PMID>
      <Article>
        <Journal>
          <Title>Nature Reviews Neuroscience</Title>
          <JournalIssue>
            <PubDate>
              <Year>2015</Year>
              <Month>May</Month>
              <Day>12</Day>
            </PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>Consciousness: here, there and everywhere?</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Integrated information theory.</AbstractText>
          <AbstractText Label="CONCLUSION">Testable predictions.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author>
            <LastName>Tononi</LastName>
            <ForeName>Giulio</ForeName>
          </Author>
          <Author>
            <LastName>Koch</LastName>
            <ForeName>Christof</ForeName>
          </Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1098/rstb.2014.0167</ArticleId>
        <ArticleId IdType="pmc">PMC4387509</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""

PUBMED_ESUMMARY_JSON = {
    "result": {
        "uids": ["25844066"],
        "25844066": {
            "uid": "25844066",
            "pubdate": "2015 May 19",
            "epubdate": "2015 Apr 6",
            "title": "Consciousness: here, there and everywhere?",
            "authors": [{"name": "Tononi G"}, {"name": "Koch C"}],
        },
    }
}

PMC_ESUMMARY_JSON = {
    "result": {
        "uids": ["4387509"],
        "4387509": {
            "uid": "4387509",
            "pubdate": "2015 May 19",
            "fulljournalname": "Philosophical Transactions of the Royal Society B",
            "title": "Consciousness: here, there and everywhere?",
            "authors": [{"name": "Tononi G"}, {"name": "Koch C"}],
            "articleids": [
                {"idtype": "doi", "value": "10.1098/rstb.2014.0167"},
                {"idtype": "pmid", "value": "25844066"},
                {"idtype": "pmcid", "value": "PMC4387509"},
            ],
        },
    }
}

CROSSREF_ONLINE_ONLY = {
    "message": {
        "DOI": "10.3389/fpsyg.2015.00500",
        "title": ["The attention schema theory: a mechanistic account of subjective awareness"],
        "author": [
            {"given": "Michael S. A.", "family": "Graziano"},
            {"given": "Taylor W.", "family": "Webb"},
        ],
        "container-title": ["Frontiers in Psychology"],
        "published-online": {"date-parts": [[2015, 4, 23]]},
        "abstract": "<jats:p>A mechanistic account of <i>awareness</i>.</jats:p>",
        "is-referenced-by-count": 310,
        "URL": "https://doi.org/10.3389/fpsyg.2015.00500",
    }
}

CROSSREF_MULTI_DATE_CSL = {
    "DOI": "10.1038/s41586-024-07930-y",
    "title": "Self–Supervised Representation Learning for Gödelian Systems",
    "author": [
        {"given": "María", "family": "García-López"},
        {"given": "Jürgen", "family": "Müller"},
        {"given": "Erik", "family": "Sørensen"},
    ],
    "published-print": {"date-parts": [[2024, 1, 15]]},
    "published-online": {"date-parts": [[2023, 12, 18]]},
}

OPENLIBRARY_BOOK_BY_STATEMENT = {
    "key": "/books/OL26000000M",
    "title": "Consciousness and the Brain: Deciphering How the Brain Codes Our Thoughts",
    "by_statement": "Stanislas Dehaene",
    "publish_date": "2014",
    "publishers": ["Viking"],
}

OPENLIBRARY_BOOK_AUTHOR_KEYS = {
    "key": "/books/OL12345M",
    "title": "Gödel, Escher, Bach: An Eternal Golden Braid",
    "publish_date": "Feb 1979",
    "authors": [{"key": "/authors/OL23919A"}],
}

OPENLIBRARY_AUTHOR = {
    "key": "/authors/OL23919A",
    "name": "Douglas R. Hofstadter",
}


# ── 1. Identifier Detection & Normalization ───────────────────────────

class TestIdentifierNormalization(unittest.TestCase):
    def test_doi_variants(self) -> None:
        cases = [
            "10.1038/s41586-024-07930-y",
            "doi:10.1038/s41586-024-07930-y",
            "DOI: 10.1038/s41586-024-07930-y",
            "https://doi.org/10.1038/s41586-024-07930-y",
            "http://dx.doi.org/10.1038/s41586-024-07930-y",
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                id_type, clean = paper_api.normalize_id(raw)
                self.assertEqual(id_type, "doi")
                self.assertEqual(clean, "10.1038/s41586-024-07930-y")

    def test_pmid_variants(self) -> None:
        for raw in ("25056061", "pmid:25056061", "PMID: 25056061"):
            with self.subTest(raw=raw):
                self.assertEqual(paper_api.normalize_id(raw), ("pmid", "25056061"))

    def test_pmc_variants(self) -> None:
        for raw in ("PMC4387509", "pmc4387509", "pmc:PMC4387509", "pmc:4387509", "PMCID:PMC4387509"):
            with self.subTest(raw=raw):
                self.assertEqual(paper_api.normalize_id(raw), ("pmc", "PMC4387509"))

    def test_arxiv_with_and_without_version(self) -> None:
        cases = [
            ("2308.08708", "2308.08708"),
            ("2308.08708v2", "2308.08708v2"),
            ("arXiv:2308.08708v1", "2308.08708v1"),
            ("https://arxiv.org/abs/2308.08708v2", "2308.08708v2"),
            ("https://arxiv.org/pdf/2308.08708v2.pdf", "2308.08708v2"),
            ("hep-th/9901001", "hep-th/9901001"),
            ("math.GT/0309136v1", "math.GT/0309136v1"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(paper_api.normalize_id(raw), ("arxiv", expected))
        self.assertEqual(paper_api.strip_arxiv_version("2308.08708v2"), "2308.08708")
        self.assertEqual(paper_api.strip_arxiv_version("2308.08708"), "2308.08708")

    def test_isbn10_and_isbn13(self) -> None:
        cases = [
            ("978-0-262-01691-9", "9780262016919"),
            ("9780262016919", "9780262016919"),
            ("isbn:978-0-262-01691-9", "9780262016919"),
            ("0-306-40615-2", "0306406152"),
            ("0306406152", "0306406152"),
            ("0-8044-2957-x", "080442957X"),
            ("080442957X", "080442957X"),
            ("ISBN:0-262-01691-5", "0262016915"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(paper_api.normalize_id(raw), ("isbn", expected))

    def test_invalid_identifiers_raise(self) -> None:
        for bad in ("", "   ", "not-an-identifier", "doi:not-a-doi", "arxiv:bad", "isbn:123"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    paper_api.normalize_id(bad)


# ── 2. Privacy, User-Agent, and Contact Email Configuration ───────────

class TestPrivacyAndUserAgent(unittest.TestCase):
    def test_default_user_agent_has_no_email(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(paper_api.get_contact_email(), "")
            self.assertEqual(paper_api.build_user_agent(""), "paper-verify/1.0")

    def test_env_var_configures_user_agent_and_crossref_mailto(self) -> None:
        captured_requests = []

        def fake_urlopen(req, timeout=30):
            captured_requests.append(req)
            return _json_response(CROSSREF_ONLINE_ONLY)

        with mock.patch.dict(os.environ, {"PAPER_API_EMAIL": "lab@example.org"}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            client = paper_api.PaperClient()
            client.fetch("10.3389/fpsyg.2015.00500")

        self.assertEqual(len(captured_requests), 1)
        req = captured_requests[0]
        self.assertIn("mailto=lab%40example.org", req.full_url)
        self.assertEqual(req.get_header("User-agent"), "paper-verify/1.0 (mailto:lab@example.org)")

    def test_no_mailto_param_when_email_unset(self) -> None:
        captured_requests = []

        def fake_urlopen(req, timeout=30):
            captured_requests.append(req)
            return _json_response(CROSSREF_ONLINE_ONLY)

        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            client = paper_api.PaperClient()
            client.fetch("10.3389/fpsyg.2015.00500")

        req = captured_requests[0]
        self.assertNotIn("mailto=", req.full_url)
        self.assertEqual(req.get_header("User-agent"), "paper-verify/1.0")

    def test_explicit_mailto_overrides_env(self) -> None:
        with mock.patch.dict(os.environ, {"PAPER_API_EMAIL": "env@example.org"}, clear=True):
            self.assertEqual(
                paper_api.get_contact_email("cli@example.org"),
                "cli@example.org",
            )

    def test_cli_mailto_and_verify_identifiers_user_agent(self) -> None:
        captured_requests = []

        def fake_urlopen(req, timeout=30):
            captured_requests.append(req)
            return _json_response(CROSSREF_MULTI_DATE_CSL)

        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"), \
             mock.patch("sys.stdout", io.StringIO()):
            rc = vi.main([
                "--doi", "10.1038/s41586-024-07930-y",
                "--expect-author", "Garcia-Lopez",
                "--mailto", "verify@example.org",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(
            captured_requests[0].get_header("User-agent"),
            "paper-verify/1.0 (mailto:verify@example.org)",
        )

    def test_per_host_rate_limiting_intervals(self) -> None:
        paper_api._last_request_time.clear()
        with mock.patch("time.monotonic", side_effect=[100.0, 100.0, 100.1, 101.0]), \
             mock.patch("time.sleep") as mock_sleep:
            paper_api._rate_limit("eutils.ncbi.nlm.nih.gov")
            paper_api._rate_limit("eutils.ncbi.nlm.nih.gov")
        mock_sleep.assert_called_once()
        self.assertAlmostEqual(mock_sleep.call_args.args[0], 0.9, places=5)


# ── 3. arXiv HTTPS URL Construction & XML Parsing ─────────────────────

class TestArxivBackend(unittest.TestCase):
    def test_arxiv_uses_https_and_strips_version_in_query(self) -> None:
        captured_urls = []

        def fake_urlopen(req, timeout=30):
            captured_urls.append(req.full_url)
            return _xml_response(ARXIV_VALID_XML)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            paper = paper_api._fetch_arxiv("2308.08708v2")

        self.assertTrue(captured_urls[0].startswith("https://export.arxiv.org/api/query?"))
        self.assertIn("id_list=2308.08708", captured_urls[0])
        self.assertNotIn("id_list=2308.08708v2", captured_urls[0])
        self.assertEqual(paper["arxiv_id"], "2308.08708v2")
        self.assertEqual(
            paper["title"],
            "Consciousness in Artificial Intelligence: Insights from the Science of Consciousness",
        )
        self.assertEqual(paper["authors"], ["Patrick Butlin", "Robert Long"])
        self.assertEqual(paper["date"], "2023-08-17")
        self.assertEqual(paper["doi"], "10.1016/j.tics.2024.01.001")
        self.assertEqual(paper["source"], "arxiv")

    def test_arxiv_empty_body_raises_fetch_error_not_not_found(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(b"")), \
             mock.patch("time.sleep"):
            with self.assertRaises(paper_api.PaperFetchError):
                paper_api._fetch_arxiv("2308.08708")

    def test_arxiv_api_errors_sentinel_vs_legit_error_title(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_xml_response(ARXIV_API_ERROR_XML)), \
             mock.patch("time.sleep"):
            with self.assertRaises(paper_api.PaperNotFoundError):
                paper_api._fetch_arxiv("9999.99999")

        with mock.patch("urllib.request.urlopen", return_value=_xml_response(ARXIV_ERROR_TITLE_LEGIT_XML)), \
             mock.patch("time.sleep"):
            paper = paper_api._fetch_arxiv("2401.00001")
            self.assertEqual(paper["title"], "Error Bounds for Stochastic Gradient Descent")

    def test_arxiv_search_percent_encodes_boolean_query(self) -> None:
        captured_urls = []

        def fake_urlopen(req, timeout=30):
            captured_urls.append(req.full_url)
            return _xml_response(ARXIV_VALID_XML)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            results = paper_api._search_arxiv("au:Butlin AND ti:Consciousness", limit=5)

        self.assertEqual(len(results), 1)
        self.assertTrue(captured_urls[0].startswith("https://export.arxiv.org/api/query?"))
        self.assertIn("search_query=au%3AButlin+AND+ti%3AConsciousness", captured_urls[0])


# ── 4. Crossref, PubMed, PMC, bioRxiv, OpenLibrary, Search Fallback ───

class TestBackendParsingAndFallback(unittest.TestCase):
    def test_crossref_online_only_preserves_date_and_strips_jats(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_json_response(CROSSREF_ONLINE_ONLY)), \
             mock.patch("time.sleep"):
            paper = paper_api._fetch_crossref("10.3389/fpsyg.2015.00500")

        self.assertEqual(paper["date"], "2015-4-23")
        self.assertEqual(paper["authors"], ["Michael S. A. Graziano", "Taylor W. Webb"])
        self.assertEqual(paper["journal"], "Frontiers in Psychology")
        self.assertEqual(paper["abstract"], "A mechanistic account of awareness.")
        self.assertEqual(paper["citation_count"], 310)
        self.assertEqual(paper["source"], "crossref")

    def test_pubmed_xml_parsing(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_xml_response(PUBMED_EFETCH_XML)), \
             mock.patch("time.sleep"):
            paper = paper_api._fetch_pubmed("25844066")

        self.assertEqual(paper["pmid"], "25844066")
        self.assertEqual(paper["pmcid"], "PMC4387509")
        self.assertEqual(paper["doi"], "10.1098/rstb.2014.0167")
        self.assertEqual(paper["authors"], ["Giulio Tononi", "Christof Koch"])
        self.assertEqual(paper["date"], "2015-May-12")
        self.assertIn("BACKGROUND: Integrated information theory.", paper["abstract"])
        self.assertEqual(paper["source"], "pubmed")

    def test_pmc_esummary_parsing(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_json_response(PMC_ESUMMARY_JSON)), \
             mock.patch("time.sleep"):
            paper = paper_api._fetch_pmc("PMC4387509")

        self.assertEqual(paper["pmcid"], "PMC4387509")
        self.assertEqual(paper["pmid"], "25844066")
        self.assertEqual(paper["doi"], "10.1098/rstb.2014.0167")
        self.assertEqual(paper["authors"], ["Tononi G", "Koch C"])
        self.assertEqual(paper["source"], "pmc")

    def test_biorxiv_retains_10_1101_segment(self) -> None:
        captured_urls = []
        payload = {
            "collection": [{
                "title": "Sample bioRxiv Preprint",
                "authors": "Alice Smith; Bob Jones",
                "date": "2024-05-17",
                "abstract": "Preprint abstract.",
            }]
        }

        def fake_urlopen(req, timeout=30):
            captured_urls.append(req.full_url)
            return _json_response(payload)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            paper = paper_api._fetch_biorxiv("10.1101/2024.05.17.594638")

        self.assertEqual(
            captured_urls[0],
            "https://api.biorxiv.org/details/biorxiv/10.1101/2024.05.17.594638/na/json",
        )
        self.assertEqual(paper["journal"], "bioRxiv (preprint)")
        self.assertEqual(paper["authors"], ["Alice Smith", "Bob Jones"])

    def test_openlibrary_resolves_author_keys(self) -> None:
        def fake_urlopen(req, timeout=30):
            if req.full_url.endswith("/isbn/0465026567.json"):
                return _json_response(OPENLIBRARY_BOOK_AUTHOR_KEYS)
            if req.full_url.endswith("/authors/OL23919A.json"):
                return _json_response(OPENLIBRARY_AUTHOR)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            book = paper_api._fetch_openlibrary("0-465-02656-7")

        self.assertEqual(book["title"], "Gödel, Escher, Bach: An Eternal Golden Braid")
        self.assertEqual(book["authors"], ["Douglas R. Hofstadter"])
        self.assertEqual(book["isbn"], "0465026567")
        self.assertEqual(book["source"], "openlibrary")

    def test_search_distinguishes_total_outage_from_empty_results(self) -> None:
        client = paper_api.PaperClient()

        # Total outage across all 4 backends -> raises PaperFetchError
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")), \
             mock.patch("time.sleep"):
            with self.assertRaises(paper_api.PaperFetchError):
                client.search("nonexistent topic")

        # At least one backend answers cleanly with zero items -> returns []
        def fake_urlopen(req, timeout=30):
            if "export.arxiv.org" in req.full_url:
                return _xml_response(ARXIV_EMPTY_FEED_XML)
            raise _http_error(429, "Too Many Requests", req.full_url)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            results = client.search("genuinely nonexistent xyzzy topic")
        self.assertEqual(results, [])

    def test_429_retries_then_succeeds(self) -> None:
        calls = {"n": 0}

        def fake_urlopen(req, timeout=30):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _http_error(429, "Too Many Requests", req.full_url)
            return _json_response(CROSSREF_ONLINE_ONLY)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep") as mock_sleep:
            paper = paper_api._fetch_crossref("10.3389/fpsyg.2015.00500")

        self.assertEqual(calls["n"], 2)
        self.assertEqual(paper["doi"], "10.3389/fpsyg.2015.00500")
        self.assertTrue(any(c.args == (2,) for c in mock_sleep.call_args_list))


# ── 5. Strict 3-Way Verdict Logic & Exit Codes ────────────────────────

class TestThreeWayVerdictLogic(unittest.TestCase):
    def test_confirmed_returns_exit_0(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_json_response(CROSSREF_MULTI_DATE_CSL)), \
             mock.patch("time.sleep"):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = vi.main([
                    "--doi", "10.1038/s41586-024-07930-y",
                    "--expect-author", "Garcia-Lopez",
                    "--expect-title", "Godelian",
                    "--expect-year", "2024",
                ])
        self.assertEqual(rc, 0)
        self.assertIn("✓", buf.getvalue())

    def test_mismatch_returns_exit_1(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_json_response(CROSSREF_MULTI_DATE_CSL)), \
             mock.patch("time.sleep"):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = vi.main([
                    "--doi", "10.1038/s41586-024-07930-y",
                    "--expect-author", "WrongAuthor",
                    "--expect-year", "1999",
                ])
        self.assertEqual(rc, 1)
        out = buf.getvalue()
        self.assertIn("✗", out)
        self.assertIn("Mismatch", out)

    def test_transient_errors_return_could_not_verify_exit_2_never_mismatch(self) -> None:
        error_cases = [
            ("http_429", _http_error(429, "Too Many Requests")),
            ("http_503", _http_error(503, "Service Unavailable")),
            ("timeout", TimeoutError("timed out")),
            ("network_error", urllib.error.URLError("DNS lookup failed")),
            ("os_error", OSError("connection reset by peer")),
        ]
        for label, exc in error_cases:
            with self.subTest(error=label):
                with mock.patch("urllib.request.urlopen", side_effect=exc), \
                     mock.patch("time.sleep"):
                    status, msg, found = vi.verify_doi(
                        "10.1038/s41586-024-07930-y",
                        expect_author="Garcia-Lopez",
                    )
                    self.assertEqual(status, vi.STATUS_COULD_NOT_VERIFY)
                    self.assertNotEqual(status, vi.STATUS_MISMATCH)
                    self.assertEqual(found, {})
                    self.assertIsNotNone(msg)

                    with mock.patch("sys.stdout", io.StringIO()):
                        rc = vi.main([
                            "--doi", "10.1038/s41586-024-07930-y",
                            "--expect-author", "Garcia-Lopez",
                        ])
                    self.assertEqual(rc, 2)

    def test_verify_arxiv_empty_body_and_api_errors_are_could_not_verify(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(b"")), \
             mock.patch("time.sleep"):
            status, msg, _ = vi.verify_arxiv("2308.08708")
            self.assertEqual(status, vi.STATUS_COULD_NOT_VERIFY)
            self.assertIn("Empty XML", msg or "")

        with mock.patch("urllib.request.urlopen", return_value=_xml_response(ARXIV_API_ERROR_XML)), \
             mock.patch("time.sleep"):
            status, msg, _ = vi.verify_arxiv("9999.99999")
            self.assertEqual(status, vi.STATUS_COULD_NOT_VERIFY)
            self.assertIn("arXiv error", msg or "")

        # Legitimate paper titled "Error Bounds ..." is NOT misclassified as an error
        with mock.patch("urllib.request.urlopen", return_value=_xml_response(ARXIV_ERROR_TITLE_LEGIT_XML)), \
             mock.patch("time.sleep"):
            status, _, found = vi.verify_arxiv("2401.00001", expect_author="Lovelace", expect_year=2024)
            self.assertEqual(status, vi.STATUS_CONFIRMED)
            self.assertEqual(found["title"], "Error Bounds for Stochastic Gradient Descent")

    def test_verify_pmid_pmc_and_isbn(self) -> None:
        def fake_urlopen(req, timeout=30):
            url = req.full_url
            if "db=pubmed" in url:
                return _json_response(PUBMED_ESUMMARY_JSON)
            if "db=pmc" in url:
                return _json_response(PMC_ESUMMARY_JSON)
            if "openlibrary.org/isbn/9780670025435.json" in url:
                return _json_response(OPENLIBRARY_BOOK_BY_STATEMENT)
            raise AssertionError(f"Unexpected URL: {url}")

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep"):
            s1, _, _ = vi.verify_pmid("25844066", expect_author="Tononi", expect_year=2015)
            s2, _, _ = vi.verify_pmc("PMC4387509", expect_author="Koch", expect_year=2015)
            s3, _, _ = vi.verify_isbn("978-0-670-02543-5", expect_author="Dehaene", expect_year=2014)

        self.assertEqual(s1, vi.STATUS_CONFIRMED)
        self.assertEqual(s2, vi.STATUS_CONFIRMED)
        self.assertEqual(s3, vi.STATUS_CONFIRMED)

    def test_batch_exit_code_precedence_and_json_output(self) -> None:
        # Precedence check: mismatch (1) > could_not_verify (2) > confirmed (0)
        self.assertEqual(vi.compute_exit_code([vi.STATUS_CONFIRMED, vi.STATUS_CONFIRMED]), 0)
        self.assertEqual(vi.compute_exit_code([vi.STATUS_CONFIRMED, vi.STATUS_COULD_NOT_VERIFY]), 2)
        self.assertEqual(
            vi.compute_exit_code([vi.STATUS_CONFIRMED, vi.STATUS_COULD_NOT_VERIFY, vi.STATUS_MISMATCH]),
            1,
        )

        refs = [
            {"type": "doi", "id": "10.1038/s41586-024-07930-y", "expect_author": "Garcia-Lopez"},
            {"id": "2308.08708", "expect_author": "Butlin"},  # auto-detected arXiv
        ]

        def fake_urlopen(req, timeout=30):
            if "doi.org" in req.full_url:
                return _json_response(CROSSREF_MULTI_DATE_CSL)
            if "export.arxiv.org" in req.full_url:
                raise _http_error(429, "Too Many Requests", req.full_url)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(refs, tf)
            batch_path = tf.name

        try:
            buf = io.StringIO()
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                 mock.patch("time.sleep"), \
                 mock.patch("sys.stdout", buf):
                rc = vi.main(["--batch", batch_path, "--json"])
            self.assertEqual(rc, 2)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["summary"]["confirmed"], 1)
            self.assertEqual(payload["summary"]["could_not_verify"], 1)
            self.assertEqual(payload["summary"]["mismatch"], 0)
        finally:
            os.unlink(batch_path)


# ── 6. Fuzzy Matching Edge Cases ──────────────────────────────────────

class TestFuzzyMatchingEdgeCases(unittest.TestCase):
    def test_diacritics_and_latin_folding(self) -> None:
        self.assertTrue(vi.match_author("Garcia", "María García"))
        self.assertTrue(vi.match_author("García", "Maria Garcia"))
        self.assertTrue(vi.match_author("Muller", "Jürgen Müller"))
        self.assertTrue(vi.match_author("Sorensen", "Erik Sørensen"))
        self.assertTrue(vi.match_author("Weiss", "Hans Weiß"))
        self.assertTrue(vi.match_author("Lukasiewicz", "Jan Łukasiewicz"))
        self.assertTrue(vi.match_author("Dehaene", "Stanislas Dehaene"))

    def test_hyphenated_surnames_and_apostrophes(self) -> None:
        self.assertTrue(vi.match_author("Garcia-Lopez", "María García-López"))
        self.assertTrue(vi.match_author("Garcia Lopez", "María García-López"))
        self.assertTrue(vi.match_author("Lopez", "María García-López"))
        self.assertTrue(vi.match_author("Smith-Jones", "Alex Smith Jones"))
        self.assertTrue(vi.match_author("O'Connor", "Jane O’Connor"))
        self.assertTrue(vi.match_author("OConnor", "Jane O'Connor"))

    def test_author_word_boundary_prevents_false_substring_match(self) -> None:
        self.assertFalse(vi.match_author("Li", "Elizabeth Smith"))
        self.assertTrue(vi.match_author("Li", "Wei Li; Jane Doe"))
        self.assertFalse(vi.match_author("Chen", "Gretchen Miller"))
        self.assertTrue(vi.match_author("Chen", "Lin Chen"))

    def test_title_matching_normalization(self) -> None:
        self.assertTrue(vi.match_title("Godel, Escher, Bach", "Gödel, Escher, Bach: An Eternal Golden Braid"))
        self.assertTrue(vi.match_title("Self-Supervised", "Self–Supervised Representation Learning"))
        self.assertTrue(vi.match_title("mechanistic account", "A <i>Mechanistic</i>   Account"))
        self.assertFalse(vi.match_title("Quantum Gravity", "Attention Is All You Need"))

    def test_year_matching_multi_date_and_preprint_tolerance(self) -> None:
        # Crossref online-first (2023) vs print issue (2024): both valid at tolerance=0
        with mock.patch("urllib.request.urlopen", return_value=_json_response(CROSSREF_MULTI_DATE_CSL)), \
             mock.patch("time.sleep"):
            s_online, _, _ = vi.verify_doi("10.1038/s41586-024-07930-y", expect_year=2023)
            s_print, _, _ = vi.verify_doi("10.1038/s41586-024-07930-y", expect_year=2024)
            s_wrong, _, _ = vi.verify_doi("10.1038/s41586-024-07930-y", expect_year=2021)

        self.assertEqual(s_online, vi.STATUS_CONFIRMED)
        self.assertEqual(s_print, vi.STATUS_CONFIRMED)
        self.assertEqual(s_wrong, vi.STATUS_MISMATCH)

        # Preprint posted 2023, cited with published year 2024:
        # strict mode (tolerance=0) flags discrepancy; tolerance=1 accepts ±1 year drift
        self.assertFalse(vi.match_year(2024, 2023, [2023], year_tolerance=0))
        self.assertTrue(vi.match_year(2024, 2023, [2023], year_tolerance=1))
        self.assertFalse(vi.match_year(2025, 2023, [2023], year_tolerance=1))
        self.assertFalse(vi.match_year(2024, None, [], year_tolerance=1))


if __name__ == "__main__":
    unittest.main()
