"""The list of materials a paper actually studied, taken from its tables.

The roster is currently built by asking the model to read the prose. On the
25 August Gobetti run that produced 42 materials for a paper describing eleven,
including `R-HDPE 15, 20, 25 … 100` — read out of phrases like "25% R-HDPE" — and
`R-HDPE 8-6`, `8-7`, `8-9`, read off figure labels. In Root causes it invented
`R-HDPE 8` thirty-two times in a paper that never mentions it.

Meanwhile six of the ten papers print the roster in structured form and the system
ignores it:

  * a recipe table — "List of compounds and their respective amounts of blending
    partners" (Pipe Compounds: A25, A50, A75, B25, B50, B75)
  * a materials key — "Used materials, sample specifications and abbreviation"
    (PP contamination: rPE-HD, rPP, C, vPE-HD)
  * the row labels, or column headings, of a results table

Those lists are authoritative, complete and free. Reading them costs no tokens and
cannot hallucinate. Where a paper prints no such list — Defining quality and
Anchoring ties name no samples at all — that is worth knowing too, because it means
every name the model offers is unverifiable rather than merely suspect.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "pipeline"))

import make_answer_key as keys                 # noqa: E402
import trust                                   # noqa: E402
from backend import pdf_tables                 # noqa: E402

# A row or column label that is not the name of a material.
NOT_A_NAME = (
    re.compile(r"^\s*[-+<>≤≥]?\s*\d"),                # a value: "212.9 ±1.9", ">20b"
    re.compile(r"^\s*\("),                            # a qualifier: "(tempered) [◦C]"
    re.compile(r"^\s*table\s", re.IGNORECASE),        # the caption
    re.compile(r"\[[^\]]*\]\s*$"),                    # a property: "Yield stress [MPa]"
    re.compile(r"^\s*(mean|average|std|sample|property|unit|material)s?\s*$", re.IGNORECASE),
)

MAX_NAME_WORDS = 6

# Words that belong to prose or to a table's furniture. A material name may be a
# phrase — "Virgin PE-HD (Blow Molding Grade)" is real — but it does not contain
# these. Found on a paper held out of the design: a broken header produced the
# "materials" `Test method BL3` and `viscosity and Mark–Houwink`, and both would
# have been offered to the model as names to prefer.
PROSE_WORDS = {
    "and", "the", "of", "for", "with", "from", "using", "by", "test", "method",
    "results", "properties", "value", "values", "obtained", "calculated",
    "measured", "average", "sample", "samples", "table", "according", "based",
    "versus", "between", "shown", "given", "see", "resulted", "comparing",
}


import safely  # noqa: E402

def plausible(name: str) -> bool:
    """Could this string be the name of a material?

    Deliberately loose. The roster is used to verify names, so a wrong entry here
    lets a bad record through, but a missing entry throws a good one away — and
    the second is the more common failure. Anything genuinely ambiguous is kept.
    """
    text = " ".join(str(name or "").split())
    if not text or len(text) > 60 or len(text.split()) > MAX_NAME_WORDS:
        return False
    if any(pattern.search(text) for pattern in NOT_A_NAME):
        return False
    words = {w.strip("()[],.").lower() for w in text.split()}
    return not (words & PROSE_WORDS)


def from_tables(pdf: Path) -> dict:
    """Materials named in this paper's tables, and where each came from."""
    found: dict[str, str] = {}
    sources: list[str] = []

    for region in pdf_tables.find_tables(pdf):
        kind = trust.classify_table(region.caption)
        if kind == trust.REFERENCE:
            continue                      # other people's materials, not this paper's
        grid = pdf_tables.grid(pdf, region)
        if len(grid) < 2:
            continue

        first_body = next((i for i, row in enumerate(grid)
                           if any(keys.is_value(c) for c in row)), len(grid))
        if first_body >= len(grid):
            continue

        if kind == trust.MATERIALS_KEY:
            # A key table maps a description to a short name — "Recycled extrusion
            # blow molded PE-HD from detergent bottle bodies | rPE-HD | 0.34a". The
            # name the rest of the paper uses is the abbreviation, not the row
            # label, so taking row labels here found nothing at all.
            names = [cell for row in grid[first_body:] for cell in row]
        elif keys.transposed(grid, first_body):
            names = list(keys.sample_row(grid, first_body))
        else:
            names = [keys.label_of(row)[0] for row in grid[first_body:]
                     if any(keys.is_value(c) for c in row)]

        kept = [n.strip() for n in names if plausible(n)]
        if kept:
            sources.append(f"Table {region.number} ({kind})")
        for name in kept:
            found.setdefault(name, f"Table {region.number}")

    return {"names": sorted(found), "where": found, "sources": sources}


def merge(from_pdf: dict, from_prose: list[str], paper_text: str = "") -> dict:
    """Combine the table roster with whatever the text pass proposed.

    A name from a table is trusted. A name only the prose offers is kept but
    marked, because some materials genuinely appear nowhere in a table — Gobetti
    discusses PE100 and R-LDPE without tabulating them — and dropping those would
    lose real records. The point is not to silence the text pass but to stop it
    being the only voice.
    """
    table_names = list(from_pdf["names"])
    lowered = {n.lower() for n in table_names}
    candidates = [n for n in from_prose
                  if n and n.lower() not in lowered and plausible(n)]

    # A name the prose alone offers has to at least be written in the paper.
    # Without this the roster handed to the table pass still contained "R-HDPE 15"
    # and "R-HDPE 8-6" — read out of "25% R-HDPE" and off a figure label — and the
    # prompt asks the model to prefer roster names, so a fabrication in the list
    # invites the same fabrication back in the answer.
    if paper_text:
        extra = [n for n in candidates if trust.appears_in(n, paper_text)]
        invented = [n for n in candidates if n not in extra]
    else:
        extra, invented = candidates, []

    return {
        "names": table_names + extra,
        "from_tables": table_names,
        "from_prose_only": extra,
        "invented": invented,
        "sources": from_pdf["sources"],
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Show the roster each paper's tables print.")
    parser.add_argument("--folder", default=str(ROOT / "corpus" / "test_pdfs"))
    args = parser.parse_args()

    print(f"{'paper':<44}{'names':>7}  from")
    print("-" * 92)
    for pdf in sorted(Path(args.folder).glob("*.pdf")):
        result = from_tables(pdf)
        print(f"  {pdf.stem[:42]:<44}{len(result['names']):>7}  "
              f"{', '.join(result['sources']) or '— no roster in any table'}")
        if result["names"]:
            print(f"      {', '.join(result['names'][:12])}")
    return 0


if __name__ == "__main__":
    safely.guard(main)
