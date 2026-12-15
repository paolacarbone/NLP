"""Check every table record against the cell it claims to come from.

    python pipeline/check_tables.py            # every paper already extracted
    python pipeline/check_tables.py --detail   # list the mismatches

A record read from a table carries its own address:

    "Table 3, row HDPE 1, column < Gp > 80 °C"   value "12,4 ± 0,8"

The table is on the page, so that claim can simply be looked up. Find the row,
find the column, read the cell, compare. If they disagree, the record is wrong —
and we know that without anyone transcribing anything.

This exists because every accuracy figure the project had came from one paper.
Gobetti is the only paper in the corpus with a hand-made answer key, so it became
the only place anything could be measured, and it quietly turned into the thing
the system was tuned against. It is also the least representative paper we have:
the only one whose prose repeats its tables.

The check below needs no answer key, so it runs on all ten papers equally, and on
any paper added later. It cannot see everything — a value correctly copied from a
table the model misread as something else will pass — but it catches the failure
that actually dominated: the right number taken from the wrong column.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from backend import pdf_tables  # noqa: E402

LOCATION = re.compile(r"table\s*(\S+?)\s*,\s*row\s*(.+?)\s*,\s*column\s*(.+)$", re.IGNORECASE)


import safely  # noqa: E402

def numbers(text: str) -> list[str]:
    """The numbers in a string, with the decimal comma normalised."""
    return re.findall(r"-?\d+(?:[.,]\d+)?", str(text or "").replace("−", "-"))


def same_number(a: str, b: str) -> bool:
    return a.replace(",", ".") == b.replace(",", ".")


# A cell holding a measurement, as opposed to one that merely contains a digit.
# "NDR 80 °C [-]" is a heading and contains 80; treating it as a value meant a
# record pointed at the header row was compared against the heading itself and
# reported as disagreeing, instead of falling back to the sample it names.
LOOKS_LIKE_A_VALUE = re.compile(r"^\s*[<>≤≥]?\s*-?\d")


def is_a_value(cell: str | None) -> bool:
    return bool(cell) and bool(LOOKS_LIKE_A_VALUE.match(str(cell).strip()))


def row_label(row: list[str]) -> str:
    """The first cell with anything in it.

    Not simply row[0]: several tables are printed with an empty leading column —
    Gobetti's Table 2 puts its caption there — so the sample name sits in the
    second cell and matching on the first finds nothing.
    """
    for cell in row:
        if cell.strip():
            return " ".join(cell.lower().split())
    return ""


def find_row(grid: list[list[str]], label: str) -> list[str] | None:
    want = " ".join(str(label).lower().split())
    if not want:
        return None
    for row in grid:
        if row_label(row) == want:
            return row
    for row in grid:                       # the label may carry a stray unit or note
        if want in row_label(row):
            return row
    return None


AMBIGUOUS = -1


def _key(text: str) -> str:
    """A heading reduced to comparable characters.

    Unicode letters are kept. Stripping to [a-z0-9] turned Greek property names —
    "sigma-gamma", "epsilon-B", "eta*" — into the empty string, so those columns
    could never be found and every record carrying one went unverified.
    """
    return re.sub(r"[^\w]", "", str(text).lower(), flags=re.UNICODE)


def find_column(grid: list[list[str]], heading: str) -> int | None:
    """Which column carries this heading, allowing for a heading split over rows.

    Returns AMBIGUOUS when more than one column could be meant, so the caller can
    refuse to verify rather than guess. The Pipe Compounds recipe heads three
    columns "m%" — one per blending partner — and picking the first would confirm
    one record and silently mis-confirm the other two.
    """
    want = _key(heading)
    if not want:
        return None

    width = max(len(r) for r in grid)
    joined = []
    for column in range(width):
        parts = [r[column] for r in grid[:4] if column < len(r)]
        joined.append(_key(" ".join(parts)))

    # An exact header cell wins outright. This matters because a caption is one
    # wide run of text laid across the whole table, so its words land in every
    # column's header text — Gobetti's Table 1 is captioned "Recipe, density, Melt
    # Volume Rate MVR and Melt Flow Rate MFR", which put "MVR" into several columns
    # at once. Every record from that table was then declared ambiguous and left
    # unverified: 53 of them, on a table the system had read correctly.
    exact = sorted({i for row in grid[:4] for i in range(width)
                    if i < len(row) and _key(row[i]) == want})
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return AMBIGUOUS

    # A very short heading — "m%" reduces to "m" — matches almost anything as a
    # substring, and did: it resolved to the label column, whose header text
    # happened to contain an "m" from the word "compounds".
    if len(want) <= 2:
        return None

    matches = [i for i, text in enumerate(joined) if want in text]
    if len(matches) > 1:
        return AMBIGUOUS
    return matches[0] if matches else None


AGREES = "agrees"
DISAGREES = "disagrees"
UNRESOLVED = "unresolved"


def grids_for(pdf: Path) -> dict[str, list[list[str]]]:
    out = {}
    for region in pdf_tables.find_tables(pdf):
        rows = pdf_tables.grid(pdf, region)
        if rows:
            out[str(region.number)] = rows
    return out


def verify(record: dict, grids: dict[str, list[list[str]]]) -> tuple[str, str]:
    """Does this record's value match the cell it says it came from?

    Returns (verdict, detail). The point of it is the requirement that anything
    accepted without a human must be right: a value that cannot be confirmed
    against its own cell is not wrong, but it is not verified either, and the
    difference has to be visible rather than assumed.
    """
    text = " ".join(str(record.get("location") or "").split())
    match = LOCATION.match(text)
    if not match:
        return UNRESOLVED, "the record does not say which cell it came from"
    number, row_label, column_label = match.groups()
    grid = grids.get(number)
    if not grid:
        return UNRESOLVED, f"Table {number} could not be read as a grid"

    # The location's row label is sometimes blank — Gobetti's Table 2 is printed
    # with an empty leading column, and the model dutifully reported "row , column
    # Low temperature melting peak". The record still knows which sample it is
    # about, so use that: 44 records were unverifiable for want of a label the
    # record was already carrying.
    if not row_label.strip():
        row_label = str(record.get("sample_id") or "").strip()

    cell = _cell(grid, row_label, column_label)

    # The location's row label is not always the sample. In Karaagac's materials
    # key the model reported every record as "row Materials" — the header — so the
    # lookup landed on a cell holding a heading rather than a number, and none of
    # that paper's 20 records could be checked. The record knows its own sample.
    # Neither half of the address is reliable, and the record carries a better
    # version of both: `sample_id` and `property`. Try those before giving up.
    #
    # Karaagac's records all cited "row Materials" — the header. Root causes, after
    # the prompt was corrected, began citing the right row but the wrong column
    # ("column Sample" for a BPE content). Each on its own left a whole paper
    # unverifiable, so every candidate pairing is tried before the record is
    # declared uncheckable.
    sample = str(record.get("sample_id") or "").strip()
    prop = str(record.get("property") or "").strip()
    if not is_a_value(cell):
        for row_try, column_try in ((sample, column_label), (row_label, prop),
                                    (sample, prop)):
            if not row_try or not column_try:
                continue
            better = _cell(grid, row_try, column_try)
            if is_a_value(better):
                cell, row_label, column_label = better, row_try, column_try
                break

    if cell is None:
        # Try the table the other way round before giving up. Several papers put
        # samples across the top and properties down the side — Assessment and
        # Characterization both do — and the location is written "row <sample>,
        # column <property>" regardless. Insisting on that orientation left every
        # record in those papers unverified: 36 and 20 respectively, all of which
        # then had to be flagged for a human who had nothing to correct.
        cell = _cell(grid, column_label, row_label)
    if cell is None:
        return UNRESOLVED, (f"could not find {row_label!r} / {column_label!r} "
                            f"in Table {number}")

    printed, claimed = numbers(cell), numbers(record.get("value"))
    if not printed:
        return UNRESOLVED, f"the cell for {row_label} / {column_label} holds no number"
    if claimed and same_number(claimed[0], printed[0]):
        return AGREES, ""
    return DISAGREES, (f"the paper prints {cell.strip()!r} in that cell, "
                       f"not {str(record.get('value')).strip()!r}")


def _cell(grid: list[list[str]], row_label: str, column_label: str) -> str | None:
    row = find_row(grid, row_label)
    if row is None:
        return None
    column = find_column(grid, column_label)
    if column is None or column == AMBIGUOUS or column >= len(row):
        return None
    return row[column]


def check(folder: Path, pdf: Path) -> dict:
    blob = json.loads((folder / "table_records.json").read_text(encoding="utf-8"))
    records = blob.get("records", blob) if isinstance(blob, dict) else blob

    # Uses the same verify() the pipeline uses, so this report and the verdict
    # stored against each record can never disagree. They did: this function kept
    # its own copy of the lookup, missed the transposed-table fallback, and
    # reported one paper at 0% while the pipeline had confirmed 14 of its records.
    grids = grids_for(pdf)
    result = {"records": len(records), "checked": 0, "agree": 0,
              "wrong_cell": [], "unresolved": 0, "unaddressed": 0}

    for record in records:
        verdict, detail = verify(record, grids)
        if verdict == AGREES:
            result["checked"] += 1
            result["agree"] += 1
        elif verdict == DISAGREES:
            result["checked"] += 1
            match = LOCATION.match(" ".join(str(record.get("location") or "").split()))
            result["wrong_cell"].append({
                "sample": match.group(2) if match else "?",
                "property": match.group(3) if match else "?",
                "extracted": str(record.get("value")),
                "actually_in_that_cell": detail,
            })
        elif "does not say which cell" in detail:
            result["unaddressed"] += 1
        else:
            result["unresolved"] += 1
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true", help="list every mismatch")
    args = parser.parse_args()

    pdfs = {p.stem: p for p in (ROOT / "corpus" / "test_pdfs").glob("*.pdf")}
    doi_file = ROOT / "corpus" / "dois.json"
    by_doi = {}
    if doi_file.exists():
        by_doi = {v: k for k, v in json.loads(doi_file.read_text(encoding="utf-8")).items()
                  if isinstance(v, str)}

    rows = []
    for folder in sorted((ROOT / "experiments").iterdir()):
        if not folder.is_dir() or not (folder / "table_records.json").exists():
            continue
        stem = by_doi.get(folder.name.replace("_", "/", 1))
        pdf = pdfs.get(stem)
        if not pdf:
            continue
        rows.append((stem, check(folder, pdf)))

    if not rows:
        print("No extracted tables found to check.")
        return 1

    print(f"{'paper':<44}{'records':>8}{'checked':>9}{'agree':>7}{'wrong':>7}{'rate':>7}")
    print("-" * 82)
    for name, r in rows:
        rate = f"{r['agree'] / r['checked']:.0%}" if r["checked"] else "—"
        print(f"  {name[:42]:<44}{r['records']:>8}{r['checked']:>9}"
              f"{r['agree']:>7}{len(r['wrong_cell']):>7}{rate:>7}")

    checked = sum(r["checked"] for _, r in rows)
    agree = sum(r["agree"] for _, r in rows)
    print(f"\n  {'TOTAL':<42}{sum(r['records'] for _, r in rows):>10}{checked:>9}"
          f"{agree:>7}{checked - agree:>7}"
          f"{(f'{agree / checked:.0%}' if checked else '—'):>7}")
    print("\n  Every value is compared with the cell its own location names.")
    print("  No answer key involved, so this runs on any paper.")

    unaddressed = sum(r["unaddressed"] for _, r in rows)
    lost = sum(r["unresolved"] for _, r in rows)
    if unaddressed:
        print(f"  {unaddressed} record(s) carry no usable location and cannot be checked.")
    if lost:
        print(f"  {lost} record(s) name a cell that could not be located in the table.")
    print("  Anything not confirmed here is flagged for a person rather than trusted.")

    if args.detail:
        for name, r in rows:
            if not r["wrong_cell"]:
                continue
            print(f"\n{name[:70]}")
            for bad in r["wrong_cell"][:20]:
                print(f"    {bad['sample']:<18} {bad['property'][:24]:<26} "
                      f"said {bad['extracted'][:14]:<16} cell holds {bad['actually_in_that_cell'][:20]}")
    return 0


if __name__ == "__main__":
    safely.guard(main)
