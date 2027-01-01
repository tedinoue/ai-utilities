#!/usr/bin/env python3
"""Verify scholarly identifiers against canonical sources with strict 3-way verdicts.

Supports DOIs (doi.org / Crossref content negotiation), PMIDs and PMCIDs
(NCBI E-utilities), arXiv IDs (arXiv export API over HTTPS), and ISBN-10/13
(Open Library).

Three-way verdict contract:
  - ``confirmed``        (exit 0): canonical source returned a record and all
                                   provided expectations matched.
  - ``mismatch``         (exit 1): canonical source returned a record whose
                                   metadata contradicted an expectation.
  - ``could_not_verify`` (exit 2): verification could not complete (HTTP 429,
                                   5xx, timeout, network error, parse error,
                                   unindexed/404 record, or unknown type).

Batch exit code precedence:
  1 if any entry is ``mismatch``, else 2 if any entry is ``could_not_verify``,
  else 0 (all ``confirmed``). Transient network errors never masquerade as
  fabricated-citation mismatches.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from paper_api import (
    EMAIL_ENV_VAR,
    build_user_agent,
    get_contact_email,
    normalize_id,
    strip_arxiv_version,
)

# ── Constants ─────────────────────────────────────────────────────────

TIMEOUT = 10  # seconds per request

STATUS_CONFIRMED = "confirmed"
STATUS_MISMATCH = "mismatch"
STATUS_COULD_NOT_VERIFY = "could_not_verify"

STATUS_SYMBOLS = {
    STATUS_CONFIRMED: "✓",
    STATUS_MISMATCH: "✗",
    STATUS_COULD_NOT_VERIFY: "⚠",
}

HOST_RATE_LIMITS: dict[str, float] = {
    "eutils.ncbi.nlm.nih.gov": 1.0,  # NCBI policy without an API key
}
DEFAULT_MIN_REQUEST_INTERVAL = 0.2
_last_request_time: dict[str, float] = {}

ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}

_LATIN_FOLD = str.maketrans({
    "ß": "ss",
    "ø": "o",
    "Ø": "o",
    "æ": "ae",
    "Æ": "ae",
    "œ": "oe",
    "Œ": "oe",
    "ł": "l",
    "Ł": "l",
    "đ": "d",
    "Đ": "d",
    "ð": "d",
    "Ð": "d",
    "þ": "th",
    "Þ": "th",
})


# ── Rate limiting & HTTP helpers ──────────────────────────────────────

def _rate_limit(host: str) -> None:
    """Enforce per-host minimum interval between requests."""
    interval = HOST_RATE_LIMITS.get(host, DEFAULT_MIN_REQUEST_INTERVAL)
    now = time.monotonic()
    last = _last_request_time.get(host, 0.0)
    wait = interval - (now - last)
    if wait > 0:
        time.sleep(wait)
    _last_request_time[host] = time.monotonic()


def _fetch_bytes(
    url: str,
    headers: dict[str, str] | None = None,
    contact_email: str | None = None,
    timeout: int = TIMEOUT,
) -> tuple[bytes | None, str | None]:
    """Fetch raw bytes from URL. Returns ``(bytes, None)`` or ``(None, error)``."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "unknown"
    _rate_limit(host)

    email = get_contact_email(contact_email)
    req = urllib.request.Request(url)
    req.add_header("User-Agent", build_user_agent(email))
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), None
    except urllib.error.HTTPError as e:
        code, reason = e.code, e.reason
        e.close()
        return None, f"HTTP {code} {reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return None, str(e)


def _fetch_json(
    url: str,
    headers: dict[str, str] | None = None,
    contact_email: str | None = None,
    timeout: int = TIMEOUT,
) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch a URL and parse as JSON. Returns ``(dict, None)`` or ``(None, err)``."""
    raw, err = _fetch_bytes(
        url, headers=headers, contact_email=contact_email, timeout=timeout
    )
    if err is not None or raw is None:
        return None, err or "Empty response"
    try:
        return json.loads(raw.decode("utf-8")), None
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"JSON parse error: {e}"


def _fetch_xml(
    url: str,
    headers: dict[str, str] | None = None,
    contact_email: str | None = None,
    timeout: int = TIMEOUT,
) -> tuple[ET.Element | None, str | None]:
    """Fetch a URL and parse as XML. Rejects zero-byte bodies."""
    raw, err = _fetch_bytes(
        url, headers=headers, contact_email=contact_email, timeout=timeout
    )
    if err is not None or raw is None:
        return None, err or "Empty response"
    if not raw.strip():
        return None, "Empty XML response body (transport failure)"
    try:
        return ET.fromstring(raw), None
    except ET.ParseError as e:
        return None, f"XML parse error: {e}"


# ── Normalization & fuzzy matching ────────────────────────────────────

def normalize_text(text: str) -> str:
    """Fold diacritics, ligatures, punctuation, and case for robust matching."""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = cleaned.translate(_LATIN_FOLD)
    decomposed = unicodedata.normalize("NFKD", cleaned)
    stripped = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    folded = stripped.casefold()
    # Collapse punctuation, hyphens, dashes, and whitespace into single spaces.
    tokens = re.sub(r"[^0-9a-z]+", " ", folded).strip()
    return tokens


def _normalize_compact_apostrophe(text: str) -> str:
    """Variant normalization that strips apostrophes without splitting words."""
    without_apos = re.sub(r"['’`ʼ]", "", text)
    return normalize_text(without_apos)


def match_author(expect_author: str, found_author: str) -> bool:
    """Match an expected author/surname against a resolved author list.

    Handles diacritics (García vs Garcia, Müller vs Muller, Sørensen vs
    Sorensen), hyphenated surnames (García-López vs Garcia Lopez), apostrophes
    (O'Connor vs O’Connor vs OConnor), and enforces word boundaries so short
    surnames like ``Li`` do not falsely match inside ``Elizabeth``.
    """
    norm_exp = normalize_text(expect_author)
    norm_found = normalize_text(found_author)
    if not norm_exp or not norm_found:
        return False
    if re.search(rf"(?<!\w){re.escape(norm_exp)}(?!\w)", norm_found):
        return True

    # Retry with apostrophes removed (e.g. O'Connor vs OConnor)
    comp_exp = _normalize_compact_apostrophe(expect_author)
    comp_found = _normalize_compact_apostrophe(found_author)
    if comp_exp and comp_found and re.search(
        rf"(?<!\w){re.escape(comp_exp)}(?!\w)", comp_found
    ):
        return True
    return False


def match_title(expect_title: str, found_title: str) -> bool:
    """Match an expected title fragment against a resolved title.

    Handles diacritics, inline HTML/JATS tags, smart quotes, dashes, and
    collapsed whitespace (such as arXiv multi-line titles).
    """
    norm_exp = normalize_text(expect_title)
    norm_found = normalize_text(found_title)
    if not norm_exp or not norm_found:
        return False
    return norm_exp in norm_found


def match_year(
    expect_year: int,
    found_year: int | None,
    found_years: list[int] | set[int] | None = None,
    year_tolerance: int = 0,
) -> bool:
    """Match expected year against resolved year(s) with optional tolerance.

    When a source provides multiple publication dates (e.g., Crossref
    ``published-online`` in 2023 and ``published-print`` in 2024, or arXiv
    ``published`` and ``updated``), matching any recorded year passes.
    Setting ``year_tolerance=1`` additionally permits ±1 year drift between a
    preprint posting year and a subsequent journal publication year.
    """
    candidates: set[int] = set()
    if found_year is not None:
        candidates.add(int(found_year))
    if found_years:
        for y in found_years:
            if y is not None:
                candidates.add(int(y))
    if not candidates:
        return False
    tol = max(0, int(year_tolerance))
    target = int(expect_year)
    return any(abs(target - y) <= tol for y in candidates)


def _check_expectations(
    found: dict[str, Any],
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    year_tolerance: int = 0,
) -> tuple[str, str | None, dict[str, Any]]:
    """Compare found metadata against expectations."""
    mismatches: list[str] = []

    if expect_author:
        author_str = found.get("author", "")
        if not match_author(expect_author, author_str):
            mismatches.append(
                f'  author: expected "{expect_author}" in "{author_str}"'
            )

    if expect_title:
        title_str = found.get("title", "")
        if not match_title(expect_title, title_str):
            mismatches.append(
                f'  title: expected "{expect_title}" in "{title_str}"'
            )

    if expect_year is not None:
        found_year = found.get("year")
        found_years = found.get("years")
        if not match_year(
            expect_year, found_year, found_years, year_tolerance=year_tolerance
        ):
            if found_year is None and not found_years:
                mismatches.append(f"  year: expected {expect_year}, found none")
            else:
                mismatches.append(
                    f"  year: expected {expect_year}, found {found_year}"
                )

    if mismatches:
        return STATUS_MISMATCH, "Mismatch:\n" + "\n".join(mismatches), found
    return STATUS_CONFIRMED, None, found


# ── Per-source verifiers ──────────────────────────────────────────────

def verify_doi(
    doi: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """Verify a DOI via doi.org content negotiation (Crossref CSL-JSON)."""
    clean_doi = re.sub(
        r"^(?:doi:|https?://(?:dx\.)?doi\.org/)", "", doi.strip(), flags=re.IGNORECASE
    ).strip()
    url = f"https://doi.org/{urllib.parse.quote(clean_doi, safe='/:')}"
    data, err = _fetch_json(
        url,
        headers={"Accept": "application/json"},
        contact_email=contact_email,
    )
    if err or data is None:
        return STATUS_COULD_NOT_VERIFY, f"Fetch failed: {err}", {}

    found: dict[str, Any] = {}

    author_names = []
    for a in data.get("author", []):
        parts = []
        if a.get("given"):
            parts.append(a["given"])
        if a.get("family"):
            parts.append(a["family"])
        if parts:
            author_names.append(" ".join(parts))
        elif a.get("literal"):
            author_names.append(a["literal"])
    found["author"] = (
        "; ".join(author_names)
        if author_names
        else data.get("publisher", "unknown")
    )

    titles = data.get("title", "unknown")
    if isinstance(titles, list):
        found["title"] = titles[0] if titles else "unknown"
    else:
        found["title"] = titles if titles else "unknown"

    years: list[int] = []
    for date_field in ("published-print", "published-online", "issued", "created"):
        dp = data.get(date_field, {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            try:
                yr = int(dp[0][0])
            except (TypeError, ValueError):
                continue
            if yr not in years:
                years.append(yr)
    found["year"] = years[0] if years else None
    found["years"] = years

    return _check_expectations(
        found,
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
    )


def _verify_ncbi_esummary(
    db: str,
    numeric_id: str,
    label: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """Shared NCBI E-utilities esummary verifier for PubMed and PMC."""
    params = urllib.parse.urlencode({
        "db": db,
        "id": numeric_id,
        "retmode": "json",
    })
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{params}"
    data, err = _fetch_json(url, contact_email=contact_email)
    if err or data is None:
        return STATUS_COULD_NOT_VERIFY, f"Fetch failed: {err}", {}

    result = data.get("result", {})
    entry = result.get(str(numeric_id))
    if not entry or "error" in entry:
        error_msg = (
            entry.get("error", "unknown error")
            if isinstance(entry, dict)
            else f"{label} not found in response"
        )
        return STATUS_COULD_NOT_VERIFY, f"{label} error: {error_msg}", {}

    found: dict[str, Any] = {}
    author_names = [
        a.get("name", "") for a in entry.get("authors", []) if a.get("name")
    ]
    found["author"] = "; ".join(author_names) if author_names else "unknown"
    found["title"] = entry.get("title", "unknown")

    years: list[int] = []
    for field in ("pubdate", "epubdate"):
        raw_date = entry.get(field, "") or ""
        m = re.search(r"\b(\d{4})\b", raw_date)
        if m:
            yr = int(m.group(1))
            if yr not in years:
                years.append(yr)
    found["year"] = years[0] if years else None
    found["years"] = years

    return _check_expectations(
        found,
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
    )


def verify_pmid(
    pmid: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """Verify a PMID via NCBI E-utilities (rate-limited to 1 req/s)."""
    clean_pmid = re.sub(r"^pmid:", "", str(pmid).strip(), flags=re.IGNORECASE).strip()
    return _verify_ncbi_esummary(
        db="pubmed",
        numeric_id=clean_pmid,
        label="PubMed",
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
        contact_email=contact_email,
    )


def verify_pmc(
    pmcid: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """Verify a PubMed Central ID (PMCID) via NCBI E-utilities."""
    clean_num = re.sub(
        r"^(?:pmcid:|pmc:)?(?:pmc)?", "", str(pmcid).strip(), flags=re.IGNORECASE
    ).strip()
    return _verify_ncbi_esummary(
        db="pmc",
        numeric_id=clean_num,
        label="PMC",
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
        contact_email=contact_email,
    )


def verify_arxiv(
    arxiv_id: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """Verify an arXiv ID via the arXiv export API over HTTPS."""
    clean_id = re.sub(
        r"^(?:arxiv:|https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/)",
        "",
        arxiv_id.strip(),
        flags=re.IGNORECASE,
    ).strip()
    clean_id = re.sub(r"\.pdf$", "", clean_id, flags=re.IGNORECASE)
    bare_id = strip_arxiv_version(clean_id)
    params = urllib.parse.urlencode({"id_list": bare_id})
    url = f"https://export.arxiv.org/api/query?{params}"
    root, err = _fetch_xml(
        url,
        headers={"Accept": "application/atom+xml"},
        contact_email=contact_email,
    )
    if err or root is None:
        return STATUS_COULD_NOT_VERIFY, f"Fetch failed: {err}", {}

    entries = root.findall("atom:entry", ARXIV_NS)
    if not entries:
        return STATUS_COULD_NOT_VERIFY, "No entry found in arXiv response", {}

    entry = entries[0]
    title_el = entry.find("atom:title", ARXIV_NS)
    id_el = entry.find("atom:id", ARXIV_NS)
    id_text = id_el.text.strip() if (id_el is not None and id_el.text) else ""
    # arXiv signals invalid/malformed IDs via an <id> pointing at api/errors
    # rather than a real /abs/ URL. Matching <id> avoids false positives on
    # legitimate papers whose title contains the word "Error".
    if not id_text or "api/errors" in id_text:
        err_title = (
            " ".join(title_el.text.split())
            if (title_el is not None and title_el.text)
            else id_text or "no entry id"
        )
        return STATUS_COULD_NOT_VERIFY, f"arXiv error: {err_title}", {}

    found: dict[str, Any] = {}

    author_names = []
    for a in entry.findall("atom:author", ARXIV_NS):
        name_el = a.find("atom:name", ARXIV_NS)
        if name_el is not None and name_el.text:
            author_names.append(name_el.text.strip())
    found["author"] = "; ".join(author_names) if author_names else "unknown"

    found["title"] = (
        " ".join(title_el.text.split())
        if (title_el is not None and title_el.text)
        else "unknown"
    )

    years: list[int] = []
    for tag in ("published", "updated"):
        el = entry.find(f"atom:{tag}", ARXIV_NS)
        if el is not None and el.text:
            m = re.match(r"(\d{4})", el.text.strip())
            if m:
                yr = int(m.group(1))
                if yr not in years:
                    years.append(yr)
    found["year"] = years[0] if years else None
    found["years"] = years

    return _check_expectations(
        found,
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
    )


def verify_isbn(
    isbn: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """Verify an ISBN-10 or ISBN-13 via Open Library."""
    clean_isbn = re.sub(
        r"^isbn:", "", isbn.strip(), flags=re.IGNORECASE
    )
    clean_isbn = re.sub(r"[-\s]+", "", clean_isbn).upper()
    url = f"https://openlibrary.org/isbn/{clean_isbn}.json"
    data, err = _fetch_json(url, contact_email=contact_email)
    if err or data is None:
        return STATUS_COULD_NOT_VERIFY, f"Fetch failed: {err}", {}

    found: dict[str, Any] = {}
    found["title"] = data.get("title", "unknown")

    authors_text = data.get("by_statement", "")
    if not authors_text:
        contributions = data.get("contributions", [])
        if contributions:
            authors_text = "; ".join(contributions)
    if not authors_text:
        author_names = []
        for ak in data.get("authors", []):
            key = ak.get("key", "")
            if key:
                author_data, _ = _fetch_json(
                    f"https://openlibrary.org{key}.json",
                    contact_email=contact_email,
                )
                if author_data and author_data.get("name"):
                    author_names.append(author_data["name"])
        authors_text = "; ".join(author_names) if author_names else "unknown"
    found["author"] = authors_text

    pub_date = data.get("publish_date", "")
    year_match = re.search(r"\b(\d{4})\b", pub_date) if pub_date else None
    found["year"] = int(year_match.group(1)) if year_match else None
    found["years"] = [found["year"]] if found["year"] is not None else []

    return _check_expectations(
        found,
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
    )


# ── Formatting & orchestration ────────────────────────────────────────

def _format_found(found: dict[str, Any]) -> str:
    parts = []
    if found.get("title") and found["title"] != "unknown":
        title = found["title"]
        if len(title) > 80:
            title = title[:77] + "..."
        parts.append(f'"{title}"')
    if found.get("author") and found["author"] != "unknown":
        author = found["author"]
        if len(author) > 60:
            author = author[:57] + "..."
        parts.append(author)
    if found.get("year"):
        parts.append(str(found["year"]))
    return " | ".join(parts) if parts else "no metadata"


VERIFY_FUNCS = {
    "doi": verify_doi,
    "pmid": verify_pmid,
    "pmc": verify_pmc,
    "arxiv": verify_arxiv,
    "isbn": verify_isbn,
}


def verify_record(
    id_type: str,
    identifier: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
) -> dict[str, Any]:
    """Verify one identifier and return a structured verdict dictionary."""
    func = VERIFY_FUNCS.get(id_type.lower())
    if not func:
        return {
            "type": id_type,
            "id": identifier,
            "status": STATUS_COULD_NOT_VERIFY,
            "message": f"Unknown identifier type: {id_type}",
            "found": {},
        }

    status, message, found = func(
        identifier,
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
        contact_email=contact_email,
    )
    return {
        "type": id_type.lower(),
        "id": identifier,
        "status": status,
        "message": message,
        "found": found,
    }


def verify_one(
    id_type: str,
    identifier: str,
    expect_author: str | None = None,
    expect_title: str | None = None,
    expect_year: int | None = None,
    *,
    year_tolerance: int = 0,
    contact_email: str | None = None,
    quiet: bool = False,
) -> str:
    """Verify a single identifier, print human-readable output, return status."""
    record = verify_record(
        id_type,
        identifier,
        expect_author=expect_author,
        expect_title=expect_title,
        expect_year=expect_year,
        year_tolerance=year_tolerance,
        contact_email=contact_email,
    )
    status = record["status"]
    if not quiet:
        label = f"{id_type.upper()} {identifier}"
        symbol = STATUS_SYMBOLS[status]
        print(f"{symbol}  {label}")
        if status == STATUS_CONFIRMED:
            print(f"   {_format_found(record['found'])}")
        elif status == STATUS_MISMATCH:
            print(f"   {_format_found(record['found'])}")
            print(f"   {record['message']}")
        else:
            print(f"   {record['message']}")
    return status


def compute_exit_code(statuses: list[str]) -> int:
    """Compute strict 3-way exit code from a list of verdict statuses.

    Precedence:
      1 (mismatch) > 2 (could_not_verify) > 0 (all confirmed).
    """
    if any(s == STATUS_MISMATCH for s in statuses):
        return 1
    if any(s == STATUS_COULD_NOT_VERIFY for s in statuses):
        return 2
    return 0


# ── CLI ───────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify scholarly identifiers (DOIs, PMIDs, PMCIDs, arXiv IDs, ISBNs) "
            "against canonical sources with strict 3-way verdicts."
        )
    )

    # Single-identifier mode
    parser.add_argument("--id", dest="auto_id", help="Auto-detect identifier type")
    parser.add_argument("--doi", help="DOI to verify (e.g., 10.3389/fpsyg.2015.00500)")
    parser.add_argument("--pmid", help="PubMed ID to verify")
    parser.add_argument("--pmc", help="PubMed Central ID to verify (e.g., PMC7094941)")
    parser.add_argument("--arxiv", help="arXiv ID to verify (e.g., 2308.08708)")
    parser.add_argument("--isbn", help="ISBN-10 or ISBN-13 to verify")

    # Expected metadata
    parser.add_argument(
        "--expect-author", help="Expected author/surname (diacritic- and hyphen-tolerant)"
    )
    parser.add_argument(
        "--expect-title", help="Expected title fragment (normalized substring match)"
    )
    parser.add_argument(
        "--expect-year", type=int, help="Expected publication year"
    )
    parser.add_argument(
        "--year-tolerance",
        type=int,
        default=0,
        help="Allowed ±year difference (e.g., 1 for preprint vs published year; default 0)",
    )

    # Batch and output options
    parser.add_argument("--batch", help="Path to JSON file containing a list of references")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON output")
    parser.add_argument(
        "--mailto",
        default=None,
        help=(
            "Contact email for polite User-Agent "
            f"(defaults to ${EMAIL_ENV_VAR} if set)"
        ),
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    records: list[dict[str, Any]] = []

    if args.batch:
        try:
            with open(args.batch, "r", encoding="utf-8") as f:
                refs = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"✗  Failed to read batch file: {e}", file=sys.stderr)
            return 1

        if not isinstance(refs, list):
            print("✗  Batch file must contain a JSON array", file=sys.stderr)
            return 1

        total = len(refs)
        if not args.json_output:
            print(f"Verifying {total} identifier(s)...\n")

        for i, ref in enumerate(refs):
            if not isinstance(ref, dict):
                records.append({
                    "type": "",
                    "id": "",
                    "status": STATUS_COULD_NOT_VERIFY,
                    "message": f"Entry {i}: expected JSON object",
                    "found": {},
                })
                continue

            id_type = str(ref.get("type", "")).lower().strip()
            identifier = str(ref.get("id", "")).strip()
            if identifier and not id_type:
                try:
                    id_type, identifier = normalize_id(identifier)
                except ValueError as e:
                    records.append({
                        "type": "",
                        "id": identifier,
                        "status": STATUS_COULD_NOT_VERIFY,
                        "message": f"Entry {i}: {e}",
                        "found": {},
                    })
                    continue

            if not id_type or not identifier:
                rec = {
                    "type": id_type,
                    "id": identifier,
                    "status": STATUS_COULD_NOT_VERIFY,
                    "message": f"Entry {i}: missing 'type' or 'id'",
                    "found": {},
                }
                records.append(rec)
                if not args.json_output:
                    print(f"⚠  {rec['message']}")
                    if i < total - 1:
                        print()
                continue

            tol = ref.get("year_tolerance", args.year_tolerance)
            rec = verify_record(
                id_type,
                identifier,
                expect_author=ref.get("expect_author"),
                expect_title=ref.get("expect_title"),
                expect_year=ref.get("expect_year"),
                year_tolerance=tol,
                contact_email=args.mailto,
            )
            records.append(rec)
            if not args.json_output:
                symbol = STATUS_SYMBOLS[rec["status"]]
                print(f"{symbol}  {id_type.upper()} {identifier}")
                if rec["status"] == STATUS_CONFIRMED:
                    print(f"   {_format_found(rec['found'])}")
                elif rec["status"] == STATUS_MISMATCH:
                    print(f"   {_format_found(rec['found'])}")
                    print(f"   {rec['message']}")
                else:
                    print(f"   {rec['message']}")
                if i < total - 1:
                    print()

        statuses = [r["status"] for r in records]
        confirmed = sum(s == STATUS_CONFIRMED for s in statuses)
        mismatched = sum(s == STATUS_MISMATCH for s in statuses)
        unverified = sum(s == STATUS_COULD_NOT_VERIFY for s in statuses)

        if args.json_output:
            print(
                json.dumps(
                    {
                        "summary": {
                            "total": total,
                            "confirmed": confirmed,
                            "mismatch": mismatched,
                            "could_not_verify": unverified,
                        },
                        "results": records,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(f"\n{'=' * 40}")
            print(
                f"Results: {confirmed} confirmed, {mismatched} mismatch, "
                f"{unverified} could_not_verify out of {total}"
            )
        return compute_exit_code(statuses)

    # Single-identifier mode
    id_type: str | None = None
    identifier: str | None = None

    if args.auto_id:
        try:
            id_type, identifier = normalize_id(args.auto_id)
        except ValueError as e:
            print(f"✗  {e}", file=sys.stderr)
            return 1
    elif args.doi:
        id_type, identifier = "doi", args.doi
    elif args.pmid:
        id_type, identifier = "pmid", args.pmid
    elif args.pmc:
        id_type, identifier = "pmc", args.pmc
    elif args.arxiv:
        id_type, identifier = "arxiv", args.arxiv
    elif args.isbn:
        id_type, identifier = "isbn", args.isbn
    else:
        parser.print_help()
        return 1

    rec = verify_record(
        id_type,
        identifier,
        expect_author=args.expect_author,
        expect_title=args.expect_title,
        expect_year=args.expect_year,
        year_tolerance=args.year_tolerance,
        contact_email=args.mailto,
    )
    if args.json_output:
        print(json.dumps(rec, indent=2, ensure_ascii=False))
    else:
        symbol = STATUS_SYMBOLS[rec["status"]]
        print(f"{symbol}  {id_type.upper()} {identifier}")
        if rec["status"] == STATUS_CONFIRMED:
            print(f"   {_format_found(rec['found'])}")
        elif rec["status"] == STATUS_MISMATCH:
            print(f"   {_format_found(rec['found'])}")
            print(f"   {rec['message']}")
        else:
            print(f"   {rec['message']}")

    return compute_exit_code([rec["status"]])


if __name__ == "__main__":
    sys.exit(main())
