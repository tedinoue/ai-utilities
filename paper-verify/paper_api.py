#!/usr/bin/env python3
"""Unified academic paper and citation fetcher (pure Python stdlib).

Wraps six scholarly backends behind a single normalized record schema:
  - Crossref          (DOI resolution + search)
  - PubMed            (PMID lookup + search via NCBI E-utilities)
  - PubMed Central    (PMCID lookup via NCBI E-utilities)
  - bioRxiv / medRxiv (preprint fetch for 10.1101/ DOIs)
  - arXiv             (preprint fetch + search via export API)
  - Open Library      (ISBN-10 / ISBN-13 book metadata)
  - Semantic Scholar  (search primary + DOI/PMID/arXiv fallback)

Design invariants:
  - Zero third-party dependencies (Python 3 standard library only).
  - Polite contact email is opt-in via ``PAPER_API_EMAIL`` or ``--mailto``;
    no personal email is ever hardcoded.
  - Per-host rate limiting (1.0s minimum interval for NCBI E-utilities;
    0.2s default for other hosts) with exponential backoff on HTTP 429.
  - arXiv queries strictly use ``https://`` and reject zero-byte responses
    as transport errors rather than zero-result feeds.
  - Search separates a genuine zero-result miss (``[]``) from total backend
    outage (raises ``PaperFetchError``).

Exit codes (CLI):
  0 — success
  1 — usage / identifier error
  2 — not found
  3 — fetch / transport error
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

# ── Constants ─────────────────────────────────────────────────────────

CROSSREF_API = "https://api.crossref.org/works/"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/"
SEMANTIC_SCHOLAR_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
BIORXIV_API = "https://api.biorxiv.org/details"
OPENLIBRARY_API = "https://openlibrary.org"
# Always use https: http://export.arxiv.org 301-redirects and a non-following
# fetch can yield a zero-byte body with a 2xx-like empty parse.
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}

USER_AGENT_PRODUCT = "paper-verify/1.0"
EMAIL_ENV_VAR = "PAPER_API_EMAIL"

# Per-host polite rate limiting (seconds between consecutive requests)
_last_request_time: dict[str, float] = {}
DEFAULT_MIN_REQUEST_INTERVAL = 0.2
HOST_RATE_LIMITS: dict[str, float] = {
    "eutils.ncbi.nlm.nih.gov": 1.0,  # NCBI policy without an API key
}


def get_contact_email(override: str | None = None) -> str:
    """Return configured contact email from override or PAPER_API_EMAIL env var."""
    if override is not None:
        return override.strip()
    return os.environ.get(EMAIL_ENV_VAR, "").strip()


def build_user_agent(contact_email: str = "") -> str:
    """Construct a generic User-Agent, adding mailto only when configured."""
    email = contact_email.strip()
    if email:
        return f"{USER_AGENT_PRODUCT} (mailto:{email})"
    return USER_AGENT_PRODUCT


# ── Exceptions ────────────────────────────────────────────────────────

class PaperNotFoundError(Exception):
    """Raised when the queried backend confirms the identifier does not exist."""


class PaperFetchError(Exception):
    """Raised on network, timeout, rate-limit, server, or transport errors."""


# ── Identifier detection & normalization ──────────────────────────────

DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
ARXIV_MODERN_RE = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")
ARXIV_LEGACY_RE = re.compile(r"^[a-z-]+(?:\.[A-Z]{2})?/\d{7}(v\d+)?$")
PMID_RE = re.compile(r"^\d{1,12}$")
PMC_RE = re.compile(r"^PMC(\d+)$", re.IGNORECASE)
ISBN13_CLEAN_RE = re.compile(r"^(?:978|979)\d{10}$")
ISBN10_CLEAN_RE = re.compile(r"^\d{9}[\dX]$")

_DOI_URL_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/(.+)$", re.IGNORECASE)
_ARXIV_URL_RE = re.compile(
    r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/(.+?)(?:\.pdf)?$",
    re.IGNORECASE,
)


def _is_valid_isbn10(digits: str) -> bool:
    """Validate an uppercase 10-character ISBN-10 checksum."""
    if not ISBN10_CLEAN_RE.match(digits):
        return False
    total = 0
    for idx, ch in enumerate(digits):
        val = 10 if ch == "X" else int(ch)
        total += (10 - idx) * val
    return total % 11 == 0


def _is_valid_isbn13(digits: str) -> bool:
    """Validate a 13-digit ISBN-13 checksum."""
    if not ISBN13_CLEAN_RE.match(digits):
        return False
    total = sum(
        int(ch) * (1 if idx % 2 == 0 else 3)
        for idx, ch in enumerate(digits)
    )
    return total % 10 == 0


def _clean_isbn_chars(value: str) -> str:
    return re.sub(r"[-\s]+", "", value.strip()).upper()


def _matches_arxiv(value: str) -> bool:
    return bool(ARXIV_MODERN_RE.match(value) or ARXIV_LEGACY_RE.match(value))


def strip_arxiv_version(arxiv_id: str) -> str:
    """Strip a trailing vN version suffix from an arXiv ID."""
    return re.sub(r"v\d+$", "", arxiv_id.strip())


def normalize_id(identifier: str) -> tuple[str, str]:
    """Detect and normalize a scholarly identifier.

    Returns ``(id_type, cleaned_id)`` where ``id_type`` is one of:
    ``"doi"``, ``"pmid"``, ``"pmc"``, ``"arxiv"``, ``"isbn"``.

    Raises ``ValueError`` if the identifier cannot be recognized.
    """
    raw = identifier.strip()
    if not raw:
        raise ValueError("Identifier cannot be empty.")

    # URL forms first
    doi_url = _DOI_URL_RE.match(raw)
    if doi_url:
        rest = urllib.parse.unquote(doi_url.group(1).strip())
        if DOI_RE.match(rest):
            return "doi", rest

    arxiv_url = _ARXIV_URL_RE.match(raw)
    if arxiv_url:
        rest = arxiv_url.group(1).strip()
        if _matches_arxiv(rest):
            return "arxiv", rest

    # Explicit scheme prefixes
    lower = raw.lower()
    if lower.startswith("doi:"):
        rest = raw[4:].strip()
        if DOI_RE.match(rest):
            return "doi", rest
        raise ValueError(f"Invalid DOI after 'doi:' prefix: '{identifier}'")

    if lower.startswith("pmid:"):
        rest = raw[5:].strip()
        if PMID_RE.match(rest):
            return "pmid", rest
        raise ValueError(f"Invalid PMID after 'pmid:' prefix: '{identifier}'")

    if lower.startswith("pmcid:") or lower.startswith("pmc:"):
        rest = raw.split(":", 1)[1].strip()
        m = PMC_RE.match(rest)
        if m:
            return "pmc", f"PMC{m.group(1)}"
        if rest.isdigit():
            return "pmc", f"PMC{rest}"
        raise ValueError(f"Invalid PMC ID after prefix: '{identifier}'")

    if lower.startswith("arxiv:"):
        rest = raw[6:].strip()
        if _matches_arxiv(rest):
            return "arxiv", rest
        raise ValueError(f"Invalid arXiv ID after 'arxiv:' prefix: '{identifier}'")

    if lower.startswith("isbn:"):
        rest = _clean_isbn_chars(raw[5:])
        if ISBN13_CLEAN_RE.match(rest) or ISBN10_CLEAN_RE.match(rest):
            return "isbn", rest
        raise ValueError(f"Invalid ISBN after 'isbn:' prefix: '{identifier}'")

    # Bare identifier auto-detection
    if DOI_RE.match(raw):
        return "doi", raw

    pmc_match = PMC_RE.match(raw)
    if pmc_match:
        return "pmc", f"PMC{pmc_match.group(1)}"

    if _matches_arxiv(raw):
        return "arxiv", raw

    # Check ISBN-13 and ISBN-10 before PMID so 13-digit or hyphenated/X ISBNs
    # are never misclassified as PMIDs.
    isbn_clean = _clean_isbn_chars(raw)
    has_separators = bool(re.search(r"[-\s]", raw))
    if ISBN13_CLEAN_RE.match(isbn_clean) and (has_separators or _is_valid_isbn13(isbn_clean)):
        return "isbn", isbn_clean
    if ISBN10_CLEAN_RE.match(isbn_clean) and (
        has_separators
        or isbn_clean.endswith("X")
        or isbn_clean.startswith("0")
        or _is_valid_isbn10(isbn_clean)
    ):
        return "isbn", isbn_clean

    if PMID_RE.match(raw):
        return "pmid", raw

    raise ValueError(
        f"Cannot detect identifier type for '{identifier}'. "
        "Expected DOI (10.xxxx/...), PMID (digits), PMC (PMCxxxxxxx), "
        "arXiv (YYMM.NNNNN[vN]), or ISBN-10/ISBN-13."
    )


def detect_id_type(identifier: str) -> str:
    """Return 'doi', 'pmid', 'pmc', 'arxiv', or 'isbn'. Raises ValueError if unrecognized."""
    id_type, _ = normalize_id(identifier)
    return id_type


# ── HTTP helpers ──────────────────────────────────────────────────────

def _rate_limit(host: str) -> None:
    interval = HOST_RATE_LIMITS.get(host, DEFAULT_MIN_REQUEST_INTERVAL)
    now = time.monotonic()
    last = _last_request_time.get(host, 0.0)
    wait = interval - (now - last)
    if wait > 0:
        time.sleep(wait)
    _last_request_time[host] = time.monotonic()


def _get(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    max_retries: int = 3,
    contact_email: str | None = None,
) -> bytes:
    """HTTP GET with per-host rate limiting, retry-on-429, and clean errors."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "unknown"
    email = get_contact_email(contact_email)

    hdrs = {"User-Agent": build_user_agent(email), "Accept": "application/json"}
    if headers:
        hdrs.update(headers)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        _rate_limit(host)
        req = urllib.request.Request(url, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            code, reason = e.code, e.reason
            e.close()
            if code == 404:
                raise PaperNotFoundError(f"Not found: {url}") from e
            if code == 429 and attempt < max_retries - 1:
                backoff = 2 ** (attempt + 1)
                print(
                    f"Rate limited by {host}, "
                    f"retrying in {backoff}s ({attempt + 1}/{max_retries})...",
                    file=sys.stderr,
                )
                time.sleep(backoff)
                last_exc = PaperFetchError(
                    f"HTTP {code} from {host}: {reason}"
                )
                continue
            raise PaperFetchError(
                f"HTTP {code} from {host}: {reason}"
            ) from e
        except urllib.error.URLError as e:
            raise PaperFetchError(
                f"Network error reaching {host}: {e.reason}"
            ) from e
        except (TimeoutError, OSError) as e:
            raise PaperFetchError(
                f"Transport error reaching {host}: {e}"
            ) from e

    raise last_exc or PaperFetchError(f"Failed after {max_retries} retries")


def _get_json(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    max_retries: int = 3,
    contact_email: str | None = None,
) -> Any:
    raw = _get(
        url,
        headers=headers,
        timeout=timeout,
        max_retries=max_retries,
        contact_email=contact_email,
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise PaperFetchError(f"Invalid JSON from {url}: {e}") from e


def _get_xml(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    max_retries: int = 3,
    contact_email: str | None = None,
) -> ET.Element:
    raw = _get(
        url,
        headers=headers,
        timeout=timeout,
        max_retries=max_retries,
        contact_email=contact_email,
    )
    try:
        return ET.fromstring(raw)
    except ET.ParseError as e:
        raise PaperFetchError(f"Invalid XML from {url}: {e}") from e


# ── Standardized paper record ────────────────────────────────────────

def _make_paper(
    title: str = "",
    authors: list[str] | None = None,
    date: str = "",
    journal: str = "",
    doi: str = "",
    pmid: str = "",
    pmcid: str = "",
    arxiv_id: str = "",
    isbn: str = "",
    abstract: str = "",
    url: str = "",
    citation_count: int | None = None,
    source: str = "",
) -> dict[str, Any]:
    return {
        "title": title,
        "authors": authors or [],
        "date": date,
        "journal": journal,
        "doi": doi,
        "pmid": pmid,
        "pmcid": pmcid,
        "arxiv_id": arxiv_id,
        "isbn": isbn,
        "abstract": abstract,
        "url": url,
        "citation_count": citation_count,
        "source": source,
    }


# ── Crossref ──────────────────────────────────────────────────────────

def _parse_crossref_item(item: dict[str, Any]) -> dict[str, Any]:
    """Parse a single Crossref work object into the standard paper schema."""
    authors = []
    for a in item.get("author", []):
        given = a.get("given", "")
        family = a.get("family", "")
        if given and family:
            authors.append(f"{given} {family}")
        elif family:
            authors.append(family)
        elif a.get("name"):
            authors.append(a["name"])

    # Use falsy defaults in the fallback chain so missing published-print
    # falls through cleanly to published-online, issued, and created.
    date_parts = (
        item.get("published-print", {}).get("date-parts")
        or item.get("published-online", {}).get("date-parts")
        or item.get("issued", {}).get("date-parts")
        or item.get("created", {}).get("date-parts")
        or []
    )
    parts = date_parts[0] if date_parts else []
    date = "-".join(str(p) for p in parts if p is not None) if parts else ""

    journal = ""
    container = item.get("container-title", [])
    if isinstance(container, list) and container:
        journal = container[0]
    elif isinstance(container, str):
        journal = container

    abstract = item.get("abstract", "")
    if abstract:
        abstract = re.sub(r"<[^>]+>", "", abstract).strip()

    doi = item.get("DOI", "")
    raw_title = item.get("title", "")
    if isinstance(raw_title, list):
        title = raw_title[0] if raw_title else ""
    else:
        title = raw_title or ""

    return _make_paper(
        title=title,
        authors=authors,
        date=date,
        journal=journal,
        doi=doi,
        abstract=abstract,
        url=item.get("URL", f"https://doi.org/{doi}" if doi else ""),
        citation_count=item.get("is-referenced-by-count"),
        source="crossref",
    )


def _fetch_crossref(
    doi: str,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch paper metadata from Crossref by DOI."""
    encoded = urllib.parse.quote(doi, safe="")
    email = get_contact_email(contact_email)
    url = f"{CROSSREF_API}{encoded}"
    if email:
        url = f"{url}?{urllib.parse.urlencode({'mailto': email})}"
    data = _get_json(
        url, timeout=timeout, max_retries=max_retries, contact_email=email
    )
    item = data.get("message", {})
    paper = _parse_crossref_item(item)
    if not paper["doi"]:
        paper["doi"] = doi
        if not paper["url"]:
            paper["url"] = f"https://doi.org/{doi}"
    return paper


def _search_crossref(
    query: str,
    limit: int = 10,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Search Crossref by free-text query."""
    email = get_contact_email(contact_email)
    query_params: dict[str, Any] = {
        "query": query,
        "rows": min(limit, 100),
        "select": (
            "DOI,title,author,container-title,published-print,"
            "published-online,issued,created,abstract,"
            "is-referenced-by-count,URL"
        ),
    }
    if email:
        query_params["mailto"] = email
    url = f"{CROSSREF_API.rstrip('/')}?{urllib.parse.urlencode(query_params)}"
    data = _get_json(
        url, timeout=timeout, max_retries=max_retries, contact_email=email
    )
    items = data.get("message", {}).get("items", [])
    return [_parse_crossref_item(it) for it in items]


# ── PubMed & PMC ──────────────────────────────────────────────────────

def _parse_pubmed_article(pa_el: ET.Element) -> dict[str, Any] | None:
    """Parse a single <PubmedArticle> XML element into the standard schema."""
    article_el = pa_el.find("./MedlineCitation/Article")
    if article_el is None:
        return None

    pmid = pa_el.findtext("./MedlineCitation/PMID", "") or ""

    title_el = article_el.find("ArticleTitle")
    title = "".join(title_el.itertext()).strip() if title_el is not None else ""

    authors = []
    for author_el in article_el.findall(".//AuthorList/Author"):
        last = author_el.findtext("LastName", "")
        first = author_el.findtext("ForeName", "")
        collective = author_el.findtext("CollectiveName", "")
        if last and first:
            authors.append(f"{first} {last}")
        elif last:
            authors.append(last)
        elif collective:
            authors.append(collective)

    date_el = article_el.find(".//Journal/JournalIssue/PubDate")
    date = ""
    if date_el is not None:
        year = date_el.findtext("Year", "")
        month = date_el.findtext("Month", "")
        day = date_el.findtext("Day", "")
        parts = [p for p in (year, month, day) if p]
        date = "-".join(parts)

    journal_el = article_el.find(".//Journal/Title")
    journal = (
        journal_el.text.strip()
        if journal_el is not None and journal_el.text
        else ""
    )

    abstract_parts = []
    for abs_el in article_el.findall(".//Abstract/AbstractText"):
        label = abs_el.get("Label", "")
        text = "".join(abs_el.itertext()).strip()
        if label:
            abstract_parts.append(f"{label}: {text}")
        else:
            abstract_parts.append(text)
    abstract = "\n".join(abstract_parts)

    doi = ""
    pmcid = ""
    for id_el in pa_el.findall("./PubmedData/ArticleIdList/ArticleId"):
        id_type = id_el.get("IdType")
        if id_type == "doi" and id_el.text and not doi:
            doi = id_el.text.strip()
        elif id_type == "pmc" and id_el.text and not pmcid:
            pmcid = id_el.text.strip()

    url_out = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if doi:
        url_out = f"https://doi.org/{doi}"

    return _make_paper(
        title=title,
        authors=authors,
        date=date,
        journal=journal,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        abstract=abstract,
        url=url_out,
        source="pubmed",
    )


def _fetch_pubmed(
    pmid: str,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch paper metadata from PubMed by PMID."""
    params = urllib.parse.urlencode({
        "db": "pubmed",
        "id": pmid,
        "retmode": "xml",
        "rettype": "abstract",
    })
    url = f"{PUBMED_EFETCH}?{params}"
    root = _get_xml(
        url,
        headers={"Accept": "application/xml"},
        timeout=timeout,
        max_retries=max_retries,
        contact_email=contact_email,
    )
    pa_el = root.find(".//PubmedArticle")
    paper = _parse_pubmed_article(pa_el) if pa_el is not None else None
    if paper is None:
        raise PaperNotFoundError(f"PMID {pmid} not found in PubMed")
    return paper


def _fetch_pmc(
    pmcid: str,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch paper metadata from PubMed Central by PMCID (e.g. PMC7094941)."""
    numeric_id = re.sub(r"^PMC", "", pmcid.strip(), flags=re.IGNORECASE)
    params = urllib.parse.urlencode({
        "db": "pmc",
        "id": numeric_id,
        "retmode": "json",
    })
    url = f"{PUBMED_ESUMMARY}?{params}"
    data = _get_json(
        url, timeout=timeout, max_retries=max_retries, contact_email=contact_email
    )
    entry = data.get("result", {}).get(numeric_id)
    if not entry or "error" in entry:
        raise PaperNotFoundError(f"PMCID {pmcid} not found in PubMed Central")

    authors = [
        a.get("name", "") for a in entry.get("authors", []) if a.get("name")
    ]
    doi = ""
    pmid = ""
    for aid in entry.get("articleids", []):
        if aid.get("idtype") == "doi" and aid.get("value") and not doi:
            doi = aid["value"].strip()
        elif aid.get("idtype") == "pmid" and aid.get("value") and not pmid:
            pmid = aid["value"].strip()

    canonical_pmc = f"PMC{numeric_id}"
    date = entry.get("pubdate", "") or entry.get("epubdate", "")
    journal = entry.get("fulljournalname", "") or entry.get("source", "")
    url_out = f"https://pmc.ncbi.nlm.nih.gov/articles/{canonical_pmc}/"
    if doi:
        url_out = f"https://doi.org/{doi}"

    return _make_paper(
        title=entry.get("title", ""),
        authors=authors,
        date=date,
        journal=journal,
        doi=doi,
        pmid=pmid,
        pmcid=canonical_pmc,
        url=url_out,
        source="pmc",
    )


def _search_pubmed(
    query: str,
    limit: int = 10,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Search PubMed by free-text query."""
    esearch_params = urllib.parse.urlencode({
        "db": "pubmed",
        "term": query,
        "retmax": min(limit, 100),
        "retmode": "json",
    })
    data = _get_json(
        f"{PUBMED_ESEARCH}?{esearch_params}",
        timeout=timeout,
        max_retries=max_retries,
        contact_email=contact_email,
    )
    idlist = data.get("esearchresult", {}).get("idlist", [])
    if not idlist:
        return []

    efetch_params = urllib.parse.urlencode({
        "db": "pubmed",
        "id": ",".join(idlist),
        "retmode": "xml",
        "rettype": "abstract",
    })
    root = _get_xml(
        f"{PUBMED_EFETCH}?{efetch_params}",
        headers={"Accept": "application/xml"},
        timeout=timeout,
        max_retries=max_retries,
        contact_email=contact_email,
    )

    results = []
    for pa_el in root.findall(".//PubmedArticle"):
        paper = _parse_pubmed_article(pa_el)
        if paper is not None:
            results.append(paper)
    return results


# ── Semantic Scholar ──────────────────────────────────────────────────

_S2_FIELDS = (
    "title,authors,year,venue,externalIds,abstract,url,"
    "citationCount,publicationDate,journal"
)


def _parse_s2_paper(item: dict[str, Any]) -> dict[str, Any]:
    """Parse a Semantic Scholar paper object into the standard schema."""
    authors = [
        a.get("name", "") for a in item.get("authors", []) if a.get("name")
    ]

    ext = item.get("externalIds") or {}
    doi = ext.get("DOI", "")
    pmid = ext.get("PubMed", "")
    pmcid = ext.get("PubMedCentral", "")
    if pmcid and not pmcid.upper().startswith("PMC"):
        pmcid = f"PMC{pmcid}"
    arxiv_id = ext.get("ArXiv", "")

    date = item.get("publicationDate", "") or ""
    if not date and item.get("year"):
        date = str(item["year"])

    journal = ""
    journal_obj = item.get("journal")
    if isinstance(journal_obj, dict):
        journal = journal_obj.get("name", "")
    if not journal:
        journal = item.get("venue", "")

    url = item.get("url", "")
    if doi and not url:
        url = f"https://doi.org/{doi}"

    return _make_paper(
        title=item.get("title", ""),
        authors=authors,
        date=date,
        journal=journal,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        arxiv_id=arxiv_id,
        abstract=item.get("abstract", "") or "",
        url=url,
        citation_count=item.get("citationCount"),
        source="semantic_scholar",
    )


def _fetch_s2(
    identifier: str,
    id_type: str,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch from Semantic Scholar by DOI, PMID, PMC, or arXiv ID."""
    if id_type == "doi":
        paper_id = f"DOI:{identifier}"
    elif id_type == "pmid":
        paper_id = f"PMID:{identifier}"
    elif id_type == "pmc":
        paper_id = f"PMCID:{identifier}"
    elif id_type == "arxiv":
        paper_id = f"ARXIV:{strip_arxiv_version(identifier)}"
    else:
        paper_id = identifier

    encoded = urllib.parse.quote(paper_id, safe="")
    url = f"{SEMANTIC_SCHOLAR_API}{encoded}?fields={_S2_FIELDS}"
    data = _get_json(
        url, timeout=timeout, max_retries=max_retries, contact_email=contact_email
    )
    return _parse_s2_paper(data)


def _search_s2(
    query: str,
    limit: int = 10,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Search Semantic Scholar for papers matching query."""
    params = urllib.parse.urlencode({
        "query": query,
        "limit": min(limit, 100),
        "fields": _S2_FIELDS,
    })
    url = f"{SEMANTIC_SCHOLAR_SEARCH}?{params}"
    data = _get_json(
        url, timeout=timeout, max_retries=max_retries, contact_email=contact_email
    )
    return [_parse_s2_paper(item) for item in data.get("data", [])]


# ── bioRxiv / medRxiv ─────────────────────────────────────────────────

def _fetch_biorxiv(
    doi: str,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch preprint metadata from the bioRxiv/medRxiv details API.

    The details endpoint requires the ``10.1101/`` path segment in the URL:
    omitting it causes the server to interpret the suffix as a date range and
    return HTTP 200 with an empty ``collection``.
    """
    if doi.startswith("10.1101/"):
        doi_suffix = doi[len("10.1101/"):]
    else:
        doi_suffix = doi

    server_labels = {"biorxiv": "bioRxiv", "medrxiv": "medRxiv"}
    for server in ("biorxiv", "medrxiv"):
        url = f"{BIORXIV_API}/{server}/10.1101/{doi_suffix}/na/json"
        try:
            data = _get_json(
                url,
                timeout=timeout,
                max_retries=max_retries,
                contact_email=contact_email,
            )
            collection = data.get("collection", [])
            if collection:
                item = collection[0]
                authors_raw = item.get("authors", "")
                authors = [
                    a.strip() for a in authors_raw.split(";") if a.strip()
                ]
                return _make_paper(
                    title=item.get("title", ""),
                    authors=authors,
                    date=item.get("date", ""),
                    journal=f"{server_labels[server]} (preprint)",
                    doi=f"10.1101/{doi_suffix}",
                    abstract=item.get("abstract", ""),
                    url=f"https://doi.org/10.1101/{doi_suffix}",
                    source=server,
                )
        except (PaperNotFoundError, PaperFetchError):
            continue

    raise PaperNotFoundError(f"Not found on bioRxiv or medRxiv: {doi}")


# ── Open Library (ISBN) ───────────────────────────────────────────────

def _parse_openlibrary_book(
    isbn: str,
    data: dict[str, Any],
    resolved_authors: list[str] | None = None,
) -> dict[str, Any]:
    """Parse an Open Library ISBN JSON object into the standard schema."""
    authors: list[str] = []
    if resolved_authors:
        authors = resolved_authors
    elif data.get("by_statement"):
        authors = [data["by_statement"].strip()]
    elif data.get("contributions"):
        authors = [c.strip() for c in data["contributions"] if c.strip()]

    publishers = data.get("publishers") or []
    journal = publishers[0] if publishers else ""
    key = data.get("key", "")
    url = f"{OPENLIBRARY_API}{key}" if key else f"{OPENLIBRARY_API}/isbn/{isbn}"

    return _make_paper(
        title=data.get("title", ""),
        authors=authors,
        date=data.get("publish_date", ""),
        journal=journal,
        isbn=isbn,
        url=url,
        source="openlibrary",
    )


def _fetch_openlibrary(
    isbn: str,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch book metadata from Open Library by ISBN-10 or ISBN-13."""
    clean_isbn = _clean_isbn_chars(isbn)
    url = f"{OPENLIBRARY_API}/isbn/{clean_isbn}.json"
    data = _get_json(
        url, timeout=timeout, max_retries=max_retries, contact_email=contact_email
    )

    resolved_authors: list[str] = []
    if not data.get("by_statement") and not data.get("contributions"):
        for ak in data.get("authors", []):
            key = ak.get("key", "")
            if key:
                try:
                    author_data = _get_json(
                        f"{OPENLIBRARY_API}{key}.json",
                        timeout=timeout,
                        max_retries=max_retries,
                        contact_email=contact_email,
                    )
                    name = author_data.get("name", "").strip()
                    if name:
                        resolved_authors.append(name)
                except (PaperNotFoundError, PaperFetchError):
                    continue

    return _parse_openlibrary_book(clean_isbn, data, resolved_authors or None)


# ── arXiv ─────────────────────────────────────────────────────────────

def _parse_arxiv_entry(entry: ET.Element) -> dict[str, Any]:
    """Parse one Atom <entry> from the arXiv export API."""
    def _text(tag: str) -> str:
        el = entry.find(f"atom:{tag}", ARXIV_NS)
        return " ".join(el.text.split()) if el is not None and el.text else ""

    raw_id = _text("id")
    arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else ""

    authors = []
    for a in entry.findall("atom:author", ARXIV_NS):
        name = a.find("atom:name", ARXIV_NS)
        if name is not None and name.text:
            authors.append(name.text.strip())

    doi_el = entry.find("{http://arxiv.org/schemas/atom}doi")
    doi = doi_el.text.strip() if doi_el is not None and doi_el.text else ""

    return _make_paper(
        title=_text("title"),
        authors=authors,
        date=_text("published")[:10],
        journal="arXiv (preprint)",
        doi=doi,
        arxiv_id=arxiv_id,
        abstract=_text("summary"),
        url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id,
        source="arxiv",
    )


def _arxiv_query(
    params: dict[str, str],
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> list[ET.Element]:
    """Run an arXiv export-API query and return Atom <entry> elements.

    Rejects zero-byte bodies as transport failures rather than empty feeds.
    """
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"
    raw = _get(
        url,
        headers={"Accept": "application/atom+xml"},
        timeout=timeout,
        max_retries=max_retries,
        contact_email=contact_email,
    )
    if not raw.strip():
        raise PaperFetchError(
            f"arXiv returned an empty body ({len(raw)} bytes) for {url} — "
            "transport failure, not a zero-result search."
        )
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise PaperFetchError(f"Invalid XML from arXiv: {e}") from e
    return root.findall("atom:entry", ARXIV_NS)


def _fetch_arxiv(
    arxiv_id: str,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch preprint metadata from the arXiv export API by ID."""
    bare_id = strip_arxiv_version(arxiv_id)
    entries = _arxiv_query(
        {"id_list": bare_id, "max_results": "1"},
        contact_email=contact_email,
        timeout=timeout,
        max_retries=max_retries,
    )
    if not entries:
        raise PaperNotFoundError(f"Not found on arXiv: {arxiv_id}")

    entry = entries[0]
    id_el = entry.find("atom:id", ARXIV_NS)
    id_text = id_el.text.strip() if id_el is not None and id_el.text else ""
    if not id_text or "api/errors" in id_text:
        raise PaperNotFoundError(f"Not found on arXiv: {arxiv_id}")

    return _parse_arxiv_entry(entry)


def _search_arxiv(
    query: str,
    limit: int = 10,
    contact_email: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Search arXiv metadata/full-text with percent-encoded query operators."""
    search_query = (
        query if re.match(r"^\w{2,3}:", query.strip()) else f'all:"{query}"'
    )
    entries = _arxiv_query(
        {
            "search_query": search_query,
            "start": "0",
            "max_results": str(limit),
        },
        contact_email=contact_email,
        timeout=timeout,
        max_retries=max_retries,
    )
    return [_parse_arxiv_entry(e) for e in entries]


# ── Public API (PaperClient) ─────────────────────────────────────────

class PaperClient:
    """Unified academic paper client. Pure stdlib, zero third-party deps."""

    def __init__(
        self,
        contact_email: str | None = None,
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.contact_email = get_contact_email(contact_email)
        self.timeout = timeout
        self.max_retries = max_retries

    def fetch(self, identifier: str) -> dict[str, Any]:
        """Fetch paper or book metadata by DOI, PMID, PMC, arXiv, or ISBN.

        Routing strategy:
          DOI   -> bioRxiv/medRxiv (for 10.1101/) -> Crossref -> Semantic Scholar
          PMID  -> PubMed -> Semantic Scholar
          PMC   -> PubMed Central -> Semantic Scholar
          arXiv -> arXiv export API -> Semantic Scholar
          ISBN  -> Open Library
        """
        id_type, clean_id = normalize_id(identifier)
        kw = {
            "contact_email": self.contact_email,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }

        if id_type == "doi":
            if clean_id.startswith("10.1101/"):
                try:
                    return _fetch_biorxiv(clean_id, **kw)
                except (PaperNotFoundError, PaperFetchError):
                    pass
            try:
                return _fetch_crossref(clean_id, **kw)
            except (PaperNotFoundError, PaperFetchError):
                return _fetch_s2(clean_id, id_type, **kw)

        if id_type == "pmid":
            try:
                return _fetch_pubmed(clean_id, **kw)
            except (PaperNotFoundError, PaperFetchError):
                return _fetch_s2(clean_id, id_type, **kw)

        if id_type == "pmc":
            try:
                return _fetch_pmc(clean_id, **kw)
            except (PaperNotFoundError, PaperFetchError):
                return _fetch_s2(clean_id, id_type, **kw)

        if id_type == "arxiv":
            try:
                return _fetch_arxiv(clean_id, **kw)
            except (PaperNotFoundError, PaperFetchError):
                return _fetch_s2(clean_id, id_type, **kw)

        if id_type == "isbn":
            return _fetch_openlibrary(clean_id, **kw)

        raise ValueError(f"Unknown identifier type: {id_type}")

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search across Semantic Scholar -> Crossref -> PubMed -> arXiv.

        Falls through on error or empty result. Returns ``[]`` only if at least
        one backend responded cleanly; raises ``PaperFetchError`` if every
        backend was unavailable so an outage is never misread as "no results".
        """
        kw = {
            "contact_email": self.contact_email,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        backends = (
            ("semantic_scholar", _search_s2),
            ("crossref", _search_crossref),
            ("pubmed", _search_pubmed),
            ("arxiv", _search_arxiv),
        )
        first_error: Exception | None = None
        answered = False
        for name, fn in backends:
            try:
                results = fn(query, limit=limit, **kw)
            except (PaperFetchError, PaperNotFoundError) as e:
                if first_error is None:
                    first_error = e
                print(
                    f"search: {name} unavailable ({e}); trying next backend...",
                    file=sys.stderr,
                )
                continue
            answered = True
            if results:
                return results
        if not answered:
            raise PaperFetchError(
                f"search NOT performed — all {len(backends)} backends "
                f"unavailable; this is NOT 'no results'. First error: "
                f"{first_error}"
            )
        return []

    def cite(self, identifier: str) -> str:
        """Return a formatted citation string."""
        return format_citation(self.fetch(identifier))

    def abstract(self, identifier: str) -> str:
        """Return just the abstract text."""
        return self.fetch(identifier).get("abstract", "")


# ── Formatting ────────────────────────────────────────────────────────

def format_paper(paper: dict[str, Any]) -> str:
    """Format a paper record for human-readable terminal output."""
    lines = []
    if paper.get("title"):
        lines.append(f"Title:     {paper['title']}")
    if paper.get("authors"):
        auth_str = ", ".join(paper["authors"][:10])
        if len(paper["authors"]) > 10:
            auth_str += f" (+{len(paper['authors']) - 10} more)"
        lines.append(f"Authors:   {auth_str}")
    if paper.get("date"):
        lines.append(f"Date:      {paper['date']}")
    if paper.get("journal"):
        lines.append(f"Journal:   {paper['journal']}")
    if paper.get("doi"):
        lines.append(f"DOI:       {paper['doi']}")
    if paper.get("pmid"):
        lines.append(f"PMID:      {paper['pmid']}")
    if paper.get("pmcid"):
        lines.append(f"PMC:       {paper['pmcid']}")
    if paper.get("arxiv_id"):
        lines.append(f"arXiv:     {paper['arxiv_id']}")
    if paper.get("isbn"):
        lines.append(f"ISBN:      {paper['isbn']}")
    if paper.get("url"):
        lines.append(f"URL:       {paper['url']}")
    if paper.get("citation_count") is not None:
        lines.append(f"Citations: {paper['citation_count']}")
    lines.append(f"Source:    {paper.get('source', 'unknown')}")
    if paper.get("abstract"):
        lines.append("")
        lines.append("Abstract:")
        lines.append(paper["abstract"])
    return "\n".join(lines)


def format_citation(paper: dict[str, Any]) -> str:
    """Format a paper as a single citation string."""
    parts = []

    authors = paper.get("authors", [])
    if authors:
        if len(authors) <= 3:
            parts.append(", ".join(authors))
        else:
            parts.append(f"{authors[0]} et al.")

    date = paper.get("date", "")
    year_match = re.search(r"\b(\d{4})\b", date)
    if year_match:
        parts.append(f"({year_match.group(1)})")

    if paper.get("title"):
        parts.append(f'"{paper["title"]}"')

    if paper.get("journal"):
        parts.append(paper["journal"])

    if paper.get("doi"):
        parts.append(f"https://doi.org/{paper['doi']}")
    elif paper.get("url"):
        parts.append(paper["url"])

    return ". ".join(parts) + "."


def format_search_results(papers: list[dict[str, Any]]) -> str:
    """Format search results for terminal output."""
    if not papers:
        return "No results found."

    lines = []
    for i, paper in enumerate(papers, 1):
        authors = paper.get("authors", [])
        auth_str = ""
        if authors:
            if len(authors) <= 2:
                auth_str = ", ".join(authors)
            else:
                auth_str = f"{authors[0]} et al."

        date = paper.get("date", "")
        year_match = re.search(r"\b(\d{4})\b", date)
        year = year_match.group(1) if year_match else ""

        cite_count = paper.get("citation_count")
        cite_str = f"  [{cite_count} citations]" if cite_count is not None else ""

        lines.append(f"[{i}] {paper.get('title', '(untitled)')}")
        meta_parts = [p for p in (auth_str, year, paper.get("journal", "")) if p]
        if meta_parts:
            lines.append(f"    {' | '.join(meta_parts)}{cite_str}")
        if paper.get("doi"):
            lines.append(f"    DOI: {paper['doi']}")
        elif paper.get("url"):
            lines.append(f"    URL: {paper['url']}")
        lines.append("")

    return "\n".join(lines).rstrip()


# ── CLI ───────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper_api",
        description="Unified academic paper and citation fetcher (pure stdlib)",
    )
    parser.add_argument(
        "--mailto",
        default=None,
        help=(
            "Contact email for polite-pool User-Agent and Crossref mailto "
            f"(defaults to ${EMAIL_ENV_VAR} if set)"
        ),
    )

    shared_parent = argparse.ArgumentParser(add_help=False)
    shared_parent.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Machine-readable JSON output",
    )
    shared_parent.add_argument(
        "--mailto",
        default=argparse.SUPPRESS,
        help=(
            "Contact email for polite-pool User-Agent and Crossref mailto "
            f"(defaults to ${EMAIL_ENV_VAR} if set)"
        ),
    )

    sub = parser.add_subparsers(dest="command")

    p_fetch = sub.add_parser(
        "fetch",
        parents=[shared_parent],
        help="Fetch paper metadata by identifier",
    )
    p_fetch.add_argument("identifier", help="DOI, PMID, PMC, arXiv ID, or ISBN")

    p_search = sub.add_parser(
        "search",
        parents=[shared_parent],
        help="Search for papers across academic indexes",
    )
    p_search.add_argument("query", help="Search query")
    p_search.add_argument(
        "--limit", type=int, default=10, help="Max results (default 10)"
    )

    p_cite = sub.add_parser(
        "cite",
        parents=[shared_parent],
        help="Get formatted citation string",
    )
    p_cite.add_argument("identifier", help="DOI, PMID, PMC, arXiv ID, or ISBN")

    p_abstract = sub.add_parser(
        "abstract",
        parents=[shared_parent],
        help="Get abstract text",
    )
    p_abstract.add_argument("identifier", help="DOI, PMID, PMC, arXiv ID, or ISBN")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 1

    client = PaperClient(contact_email=args.mailto)

    try:
        if args.command == "fetch":
            paper = client.fetch(args.identifier)
            if args.json_output:
                print(json.dumps(paper, indent=2, ensure_ascii=False))
            else:
                print(format_paper(paper))

        elif args.command == "search":
            papers = client.search(args.query, limit=args.limit)
            if args.json_output:
                print(json.dumps(papers, indent=2, ensure_ascii=False))
            else:
                print(format_search_results(papers))

        elif args.command == "cite":
            citation = client.cite(args.identifier)
            if args.json_output:
                print(json.dumps({"citation": citation}))
            else:
                print(citation)

        elif args.command == "abstract":
            text = client.abstract(args.identifier)
            if not text:
                print("No abstract available.", file=sys.stderr)
                return 2
            if args.json_output:
                print(json.dumps({"abstract": text}))
            else:
                print(text)

    except PaperNotFoundError as e:
        print(f"Not found: {e}", file=sys.stderr)
        return 2
    except PaperFetchError as e:
        print(f"Fetch error: {e}", file=sys.stderr)
        return 3
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
