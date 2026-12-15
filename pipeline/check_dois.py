"""Check that each DOI really belongs to the paper filed under it.

    python pipeline/check_dois.py

Six of the ten DOIs in corpus/dois.json were looked up by title rather than taken
from the publisher's page, and a wrong one is the quietest error in the project: it
attributes a paper's measurements to a different paper entirely. Every later stage
would carry on happily — the values are right, the materials are right, only the
citation is wrong — and the mistake would surface, if ever, in somebody else's
reading list.

The check is simple: ask Crossref what that DOI actually is, and compare the title
it returns with the PDF's filename, which for this corpus is the paper's title.
Overlap of the significant words is enough to tell a match from a different paper;
it does not need to be exact, because filenames get truncated and punctuation
varies.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from backend import crossref  # noqa: E402

# Words that appear in nearly every title in this field and so say nothing about
# whether two titles are the same paper.
NOISE = {
    "the", "of", "and", "for", "a", "an", "in", "on", "to", "by", "with", "from",
    "their", "its", "as", "at", "is", "are", "using", "via", "novel", "new",
    "polyethylene", "polymer", "recycled", "recyclates", "post", "consumer",
    "study", "analysis", "properties", "performance", "effect", "effects",
}

STRONG = 0.55          # share of the PDF title's words that must appear
WEAK = 0.30            # below this, almost certainly a different paper


import safely  # noqa: E402

def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 2 and w not in NOISE}


def overlap(pdf_title: str, crossref_title: str) -> float:
    mine, theirs = words(pdf_title), words(crossref_title)
    if not mine or not theirs:
        return 0.0
    return len(mine & theirs) / len(mine)


def main() -> int:
    raw = json.loads((ROOT / "corpus" / "dois.json").read_text(encoding="utf-8"))
    entries = {k: v for k, v in raw.items() if not k.startswith("_") and isinstance(v, str)}
    looked_up = set()
    for group, titles in (raw.get("_sources") or {}).items():
        if "looked up" in group:
            looked_up = {t.split("…")[0].strip().lower() for t in titles}

    print(f"{'paper (from the filename)':<46}{'agreement':>11}  verdict")
    print("-" * 96)

    problems, unchecked, checked = [], [], []
    for stem, doi in sorted(entries.items()):
        bib = crossref.lookup(doi)
        title = str(bib.get("title") or "")
        if not title:
            unchecked.append((stem, doi))
            print(f"  {stem[:42]:<46}{'—':>11}  Crossref returned nothing")
            continue

        checked.append(stem)
        score = overlap(stem, title)
        if score >= STRONG:
            verdict = "matches"
        elif score >= WEAK:
            verdict = "CHECK BY HAND — partial match"
            problems.append((stem, doi, title, score))
        else:
            verdict = "WRONG PAPER"
            problems.append((stem, doi, title, score))
        flag = "*" if any(stem.lower().startswith(t) for t in looked_up) else " "
        print(f" {flag}{stem[:42]:<45}{score:>10.0%}  {verdict}")

    print("\n  * = DOI was looked up by title rather than taken from the publisher")

    if problems:
        print(f"\n{len(problems)} DOI(s) to look at:")
        for stem, doi, title, score in problems:
            print(f"\n  filed as : {stem[:70]}")
            print(f"  doi      : {doi}")
            print(f"  crossref : {title[:70]}")
            print(f"  agreement: {score:.0%}")
            print(f"  check    : https://doi.org/{doi}")
    elif checked:
        print(f"\nEvery one of the {len(checked)} DOI(s) checked matches the paper "
              f"it is filed under.")
    else:
        # An empty problem list because nothing could be looked up is not a pass.
        # Offline, this printed "Every DOI matches the paper it is filed under" and
        # exited 0 having verified nothing — a green light on an unperformed check,
        # from the one tool built to catch an error nothing downstream detects.
        print("\nNOTHING WAS CHECKED. No DOI could be looked up, so this says nothing")
        print("  about whether they are right. Connect to the network and run it again.")

    if unchecked:
        print(f"\n{len(unchecked)} could not be checked — no network, or not in Crossref:")
        for stem, doi in unchecked:
            print(f"    {doi}  {stem[:56]}")

    return 1 if problems or not checked else 0


if __name__ == "__main__":
    safely.guard(main)
