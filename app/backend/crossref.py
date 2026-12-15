"""Bibliographic metadata for a DOI, from Crossref.

Why not ask the AI for this: title, authors, year and journal are exactly the kind
of plausible-looking detail a language model will invent. Crossref is the
authoritative registry behind DOIs, it is free, it needs no key, and it either
returns the real record or nothing.

Used for the columns on the main page (authors, year, journal, title). Page count
comes from the PDF itself, not from here.
"""

from __future__ import annotations

import httpx

CROSSREF_URL = "https://api.crossref.org/works/{doi}"

# Crossref asks callers to identify themselves; polite callers get better service.
HEADERS = {"User-Agent": "PolymerExtraction/0.1 (University of Manchester; mailto:noreply@manchester.ac.uk)"}

_cache: dict[str, dict[str, str | int | None]] = {}


def clean_doi(raw: str) -> str:
    """Strip the common prefixes people paste along with a DOI."""
    doi = (raw or "").strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:", "DOI:"):
        if doi.lower().startswith(prefix.lower()):
            doi = doi[len(prefix):]
    return doi.strip().strip("/")


def _format_authors(items: list[dict]) -> str:
    """'Family I.; Family I.' — semicolon-separated so it survives CSV export."""
    names = []
    for a in items or []:
        family = (a.get("family") or "").strip()
        given = (a.get("given") or "").strip()
        if family and given:
            initials = " ".join(f"{p[0]}." for p in given.replace(".", " ").split() if p)
            names.append(f"{family} {initials}".strip())
        elif family:
            names.append(family)
        elif a.get("name"):
            names.append(a["name"].strip())
    return "; ".join(names)


def _year(message: dict) -> int | None:
    for key in ("published-print", "published-online", "issued", "created"):
        parts = (message.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            try:
                return int(parts[0][0])
            except (TypeError, ValueError):
                continue
    return None


def lookup(doi: str, timeout: float = 10.0) -> dict[str, str | int | None]:
    """Return {title, authors, year, journal} for a DOI. Empty values on failure.

    Never raises: a missing or unreachable record must not stop a paper being
    loaded, it just means those columns start blank and can be typed in.
    """
    doi = clean_doi(doi)
    if not doi:
        return {"title": "", "authors": "", "year": None, "journal": ""}
    if doi in _cache:
        return _cache[doi]

    result: dict[str, str | int | None] = {"title": "", "authors": "", "year": None, "journal": ""}
    try:
        response = httpx.get(CROSSREF_URL.format(doi=doi), headers=HEADERS,
                             timeout=timeout, follow_redirects=True)
        if response.status_code == 200:
            message = response.json().get("message", {})
            titles = message.get("title") or []
            containers = message.get("container-title") or []
            result = {
                "title": (titles[0] if titles else "").strip(),
                "authors": _format_authors(message.get("author", [])),
                "year": _year(message),
                "journal": (containers[0] if containers else "").strip(),
            }
    except Exception:
        # Deliberately broad: this is optional enrichment. Being offline, behind a
        # proxy, rate-limited or handed malformed JSON must never stop a paper
        # loading — the columns just start blank and can be typed in.
        pass

    _cache[doi] = result
    return result
