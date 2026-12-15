"""Build an answer key for every paper with a results table.

    python pipeline/make_answer_key.py              # show what would be made
    python pipeline/make_answer_key.py --write      # write the key files
    python pipeline/make_answer_key.py --verify     # score against the hand-made one

Why this exists. The project had exactly one answer key — Gobetti, transcribed by
eye — so it was the only paper where accuracy could be measured, and it therefore
became the paper the system was tuned against. It is also the least typical paper
in the corpus: the only one whose prose restates its tables. Every "100% precision"
claim traced back to it.

The keys here are built from the reconstructed grid rather than by hand. The grid
comes from where words sit on the page, so it is independent of the extractor, the
prompt and the model — which is what needs testing. It is not independent of the
grid code itself, and that is the honest limit of this: if a table is rebuilt
wrongly, its key is wrong in the same way.

Which is why --verify exists. Run the generator over Gobetti, compare with the
key a human transcribed, and see whether it agrees. If it reproduces a hand-made
key it can be trusted to make the others; if it does not, it is not fit to.

Only results tables are used. Recipes, materials keys and reference tables hold
compositions and other people's data, which are not measurements of this paper.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "pipeline"))

import trust                                      # noqa: E402
from backend import pdf_tables                    # noqa: E402

# A printed value. Two things beyond a bare number, both from real tables:
#
#   "≤3", ">20"   bounds — Characterization's data-sheet columns are full of them
#   "0.34a"       a footnote letter glued to the number, which in the Karaagac
#                 paper marks whether the value was measured or taken from a
#                 supplier data sheet. Without allowing it, not one row of that
#                 table registers as data and the whole table reads as empty.
VALUE = re.compile(
    r"^\s*[<>≤≥]?\s*-?\d+(?:[.,]\d+)?"
    r"(?:\s*(?:±|\+/-)\s*-?\d+(?:[.,]\d+)?)?"
    r"\s*[a-z]?\s*$")
UNIT_IN_HEADING = re.compile(r"[\[(]([^\])]+)[\])]\s*$")


import safely  # noqa: E402

def is_value(cell: str) -> bool:
    return bool(VALUE.match(str(cell or "")))


CAPTION_START = re.compile(r"^\s*table\s*\S+", re.IGNORECASE)


def is_caption_row(row: list[str]) -> bool:
    """Is this the caption rather than part of the table?

    It matters more than it sounds. A caption is one wide run of text laid across
    the whole width, so its words fall into the same columns as the headings below
    it. Joining the header rows blindly turned Assessment's sample names into
    "Tensile and Charpy vPE-1" and "standard deviations). rPE-B", and the roster
    built from them was useless.
    """
    return bool(CAPTION_START.match(" ".join(c for c in row if c.strip())))


def _without_caption(header_rows: list[list[str]], caption: str = "") -> list[list[str]]:
    """Blank the cells that are caption text, keeping the cells that are headings.

    A caption is one wide run of text laid across the table, so its words fall into
    the same columns as the headings and joining the header rows mixes the two: the
    Pipe Compounds recipe produced properties called "respective amounts of m%" and
    "blending partners. rPE-A m%", and the key built from them matched nothing.

    Removing whole rows does not work, because papers do both. Gobetti prints
    "Table 2 Thermal Behaviour | Sample | Low temperature | ..." — the caption in
    the first cell and real headings in the rest — and dropping that row loses
    every heading in the table.

    So work cell by cell against the caption the region already carries: a cell
    whose words all appear in the caption is caption, and anything else is a
    heading. That keeps Gobetti's headings and removes the recipe's caption.
    """
    known = _words(caption)
    if not known:
        return header_rows

    def is_caption_text(cell: str) -> bool:
        return bool(cell.strip()) and _words(cell) <= known

    # Never blank a column's only heading. Gobetti's caption is captured as the
    # whole line — "Table 3 Mechanical properties Sample NDR 80 °C [-] < Gp > 80 °C
    # [MPa] ..." — so the headings themselves are inside it, and removing every
    # cell that matches took the key from 132 records to 77. A cell is caption only
    # if the column has a heading somewhere else to fall back on.
    width = max((len(r) for r in header_rows), default=0)
    has_other = [
        any(column < len(row) and row[column].strip() and not is_caption_text(row[column])
            for row in header_rows)
        for column in range(width)
    ]
    return [["" if (column < len(row) and is_caption_text(row[column])
                    and has_other[column]) else cell
             for column, cell in enumerate(row)]
            for row in header_rows]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) > 1}


def sample_row(grid: list[list[str]], first_body: int) -> list[str]:
    """In a transposed table, the row carrying the sample names.

    Joining every header row — right for an ordinary table, where a heading wraps
    over several lines — is wrong here, because the caption is one wide run of text
    laid across the full width and lands in the same columns as the names below it.
    That produced samples called "Tensile and Charpy vPE-1" and "standard
    deviations). rPE-B".

    Dropping caption rows outright was worse: Gobetti prints its caption and its
    headings on the same line, so removing that line lost every heading in the
    table. Hence the narrow rule — for transposed tables only, take the last header
    row, which is the one immediately above the data and holds the names.
    """
    for row in reversed(grid[:first_body]):
        if sum(1 for c in row if c.strip()) >= 2 and not is_caption_row(row):
            return row
    return grid[first_body - 1] if first_body else []


def label_of(row: list[str]) -> tuple[str, int]:
    """The row's label and the index it sits in — tables vary in where it starts."""
    for index, cell in enumerate(row):
        if cell.strip():
            return cell.strip(), index
    return "", 0


def headings(grid: list[list[str]], first_body: int, caption: str = "") -> list[str]:
    """Column headings, joining the header rows above the first row of data."""
    width = max(len(r) for r in grid)
    header_rows = _without_caption(grid[:first_body], caption)
    out = []
    for column in range(width):
        parts = [r[column].strip() for r in header_rows
                 if column < len(r) and r[column].strip()]
        joined = " ".join(parts)
        joined = re.sub(r"^Table\s*\S+\s*", "", joined).strip()
        out.append(joined)
    return out


def split_unit(heading: str) -> tuple[str, str]:
    found = UNIT_IN_HEADING.search(heading)
    if not found:
        return heading.strip(), ""
    return heading[:found.start()].strip(), found.group(1).strip()


def transposed(grid: list[list[str]], first_body: int) -> bool:
    """Are the materials across the top rather than down the side?

    Decided on the row labels: if they read like properties — carrying a unit in
    brackets, as "Tensile modulus [MPa]" does — the table is the other way round.
    Assessment and Characterization are both printed this way.
    """
    labels = [label_of(r)[0] for r in grid[first_body:] if any(is_value(c) for c in r)]

    # Drop labels that are themselves values. In Assessment's Table 1 the property
    # names wrap over two lines — "PE melting enthalpy" on one row, "(untreated)
    # [J/g]" two rows below — so the row actually holding the numbers has no label
    # at all, and the first filled cell is the number. Counting those as labels put
    # the ratio under the threshold and the table was read the wrong way round:
    # "(untreated) [◦C]" became a sample and "212.9" became a sample.
    labels = [l for l in labels if l and not is_value(l)]
    if not labels:
        return False
    with_units = sum(1 for l in labels if UNIT_IN_HEADING.search(l))
    return with_units >= max(2, 0.6 * len(labels))


def key_for(pdf: Path, doi: str) -> dict:
    records, samples, notes = [], set(), []
    for region in pdf_tables.find_tables(pdf):
        kind = trust.classify_table(region.caption)
        if kind == trust.REFERENCE:
            notes.append(f"Table {region.number} excluded — {trust.describe_table(kind)}")
            continue
        if kind != trust.RESULTS:
            # Not excluded wholesale. Gobetti's Table 1 is captioned "Recipe,
            # density, Melt Volume Rate MVR and Melt Flow Rate MFR of tested
            # materials" — composition and measurements in one grid. Dropping the
            # table lost 22 real density and MVR values; keeping it whole would
            # have admitted the masterbatch loadings as measurements. So the
            # caption decides the default and each column decides the exception.
            notes.append(f"Table {region.number} is {kind} — composition columns skipped, "
                         "measured columns kept")
        grid = pdf_tables.grid(pdf, region)
        if len(grid) < 2:
            continue

        first_body = next((i for i, r in enumerate(grid) if any(is_value(c) for c in r)),
                          len(grid))
        if first_body >= len(grid):
            continue
        heads = headings(grid, first_body, region.caption)

        if transposed(grid, first_body):
            notes.append(f"Table {region.number} is transposed — samples are columns")
            row_of_names = sample_row(grid, first_body)
            names = {c: row_of_names[c].strip() for c in range(len(row_of_names))
                     if row_of_names[c].strip()}
            for row in grid[first_body:]:
                prop_label, label_index = label_of(row)
                if not prop_label or not any(is_value(c) for c in row):
                    continue
                prop, unit = split_unit(prop_label)
                for column, cell in enumerate(row):
                    if column == label_index or not is_value(cell):
                        continue
                    sample = names.get(column, "")
                    if not sample:
                        continue
                    samples.add(sample)
                    records.append({"sample_name": sample, "property": prop,
                                    "property_as_written": prop_label, "value": cell.strip(),
                                    "unit": unit, "location": f"Table {region.number}"})
        else:
            for row in grid[first_body:]:
                sample, label_index = label_of(row)
                if not sample or not any(is_value(c) for c in row):
                    continue
                samples.add(sample)
                for column, cell in enumerate(row):
                    if column == label_index or not is_value(cell):
                        continue
                    heading = heads[column] if column < len(heads) else ""
                    if not heading:
                        continue
                    if trust.is_composition({"property": heading}):
                        continue          # how the sample was made, not a measurement
                    prop, unit = split_unit(heading)
                    records.append({"sample_name": sample, "property": prop,
                                    "property_as_written": heading, "value": cell.strip(),
                                    "unit": unit, "location": f"Table {region.number}"})

    return {
        "paper": {"doi": doi},
        "made_by": "generated from the reconstructed table grid (pipeline/make_answer_key.py)",
        "notes": notes + [
            "Built from where the words sit on the page, so it is independent of the "
            "extractor, the prompt and the model — but not of the grid code itself.",
            "Covers results tables only. Values stated in prose or figures are not here, "
            "so recall against this key is recall against the tables, not the paper.",
        ],
        "samples": sorted(samples),
        "records": records,
    }


def norm(text) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower().strip()).replace(",", ".")


def number_of(text) -> str:
    found = re.search(r"-?\d+\.?\d*", norm(text))
    return found.group(0) if found else ""


def verify(generated: dict, hand_made: Path) -> None:
    """Does the generator reproduce a key a person made by eye?"""
    hand = json.loads(hand_made.read_text(encoding="utf-8"))["records"]

    def canon(name):
        text = norm(name)
        found = re.fullmatch(r"(?:r-)?hdpe\s*(\d+|im)", text)
        return f"r-hdpe {found.group(1)}" if found else text

    theirs = {(canon(r["sample_name"]), number_of(r["value"])) for r in hand}
    ours = {(canon(r["sample_name"]), number_of(r["value"])) for r in generated["records"]}
    shared = theirs & ours
    print(f"  hand-made key : {len(hand)} records, {len(theirs)} distinct (sample, value)")
    print(f"  generated key : {len(generated['records'])} records, {len(ours)} distinct")
    print(f"  agreement     : {len(shared)} of {len(theirs)} "
          f"({len(shared) / max(len(theirs), 1):.0%} of the hand-made key reproduced)")
    missing = theirs - ours
    if missing:
        print(f"  in the hand-made key but not generated ({len(missing)}):")
        for sample, value in sorted(missing)[:12]:
            print(f"      {sample:<22} {value}")
    extra = ours - theirs
    if extra:
        print(f"  generated but not in the hand-made key ({len(extra)}):")
        for sample, value in sorted(extra)[:12]:
            print(f"      {sample:<22} {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="check the generator against the hand-made Gobetti key")
    args = parser.parse_args()

    dois = json.loads((ROOT / "corpus" / "dois.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "experiments" / "gold_standard"

    print(f"{'paper':<46}{'samples':>9}{'records':>9}")
    print("-" * 66)
    for pdf in sorted((ROOT / "corpus" / "test_pdfs").glob("*.pdf")):
        doi = dois.get(pdf.stem, pdf.stem)
        key = key_for(pdf, doi if isinstance(doi, str) else pdf.stem)
        print(f"  {pdf.stem[:44]:<46}{len(key['samples']):>9}{len(key['records']):>9}")
        for note in key["notes"][:3]:
            if "excluded" in note or "transposed" in note:
                print(f"      {note}")

        if args.write and key["records"]:
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(doi)).strip("_")
            path = out_dir / f"key_{safe}.json"
            path.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"      written: {path.name}")

        if args.verify and "s10965-020-02332-w" in str(doi):
            print("\n  --- generator checked against the hand-transcribed key ---")
            verify(key, out_dir / "gold_gobetti.json")
            print()
    return 0


if __name__ == "__main__":
    safely.guard(main)
