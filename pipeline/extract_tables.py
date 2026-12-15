"""Stage 4 — extract measurements from the tables in a paper.

Tables need their own pass. The running-text pass reads a paper linearly and
consistently loses table contents: on the Gobetti paper it found every material
but missed most of the mechanical-properties table, because a table flattened into
a stream of text is close to unreadable.

Here each table is located by its caption, its region is read separately, and the
model is given that region alone with its caption for context. A small focused
input is far easier to read correctly than a whole paper, and every record cites
its position ("Table 3, row R-HDPE 8") so a reviewer can check it in seconds.

Deliberately text-based rather than image-based: it then works with any model,
including a local one with no vision support. Sending the cropped image to a
vision model is a later upgrade, not a prerequisite.

Usage:
    python pipeline/extract_tables.py <paper.pdf> --doi 10.1007/x
    python pipeline/extract_tables.py <paper.pdf> --doi 10.1007/x --samples roster.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import llm  # noqa: E402
import property_aliases  # noqa: E402
import trust  # noqa: E402
from backend import pdf_tables  # noqa: E402
from llm import Usage  # noqa: E402

SYSTEM = ("You read tables from scientific papers and transcribe them exactly. "
          "You never round, convert or infer a value, and you never invent rows.")

# A measurement in a table body: a number, optionally with its uncertainty.
# "124,5 ± 1,1" is one measurement, not two numbers.
VALUE_IN_TABLE = re.compile(
    r"(?<![\w.])(-?\d+(?:[.,]\d+)?)(?:\s*(?:±|\+/-)\s*-?\d+(?:[.,]\d+)?)?(?![\w])")

# Numbers that belong to the furniture rather than the data.
NOT_DATA = re.compile(r"table\s*\d|\[[^\]]*\]|iso\s*\d|astm\s*\d|°\s*c\s*\]", re.IGNORECASE)

# One extracted record — sample, property, value, unit, condition, location — comes
# to roughly this many tokens of JSON. Measured from real replies, then given room
# to spare: running out mid-list loses data, whereas an unused allowance costs
# nothing on a local model and only a little on a hosted one.
TOKENS_PER_RECORD = 95


import safely  # noqa: E402

def count_from_grid(cells: list[list[str]]) -> tuple[int, str]:
    """How many measurements a table holds, counted from its reconstructed cells.

    Much better than counting symbols in flattened text, which is what the
    fallback below does. That fallback estimated 5 values for Karaagac's table and
    12 for the Pipe Compounds recipe; the extractor returned 21 and 31, so coverage
    printed 420% and 258% — numbers that say nothing about whether the table was
    read properly, and which set an output budget far too small, so the replies
    were cut off as well.

    A cell either holds a value or it does not, so with a grid this is just
    counting. Empty cells and dashes are not measurements.
    """
    total = 0
    for row in cells:
        for cell in row:
            if VALUE_CELL.match(str(cell or "").strip()):
                total += 1
    return total, "cells"


def count_expected_values(text_lines: list[str]) -> tuple[int, str]:
    """How many measurements this table should yield, and how sure we are.

    Returns (count, basis). Two ways of counting, in order of trustworthiness:

    "uncertainties" — when a table reports "124,5 ± 1,1" for every entry, the
        number of ± symbols IS the number of measurements. On the Gobetti tables
        this gives 22, 44 and 44, which are exactly right.

    "numbers" — otherwise, count the numbers printed. This over-counts, because
        row labels ("R-HDPE 8") and recipe percentages contain digits too, so it
        is only good enough to notice a table that was read very badly.

    Per-table completeness is far more useful than sweeping the whole paper for
    stray numbers: "Table 3 prints 44 values and we got 12" says what to do next.
    """
    joined = " ".join(text_lines)
    uncertainties = joined.count("±") + joined.count("+/-")
    if uncertainties >= 3:
        return uncertainties, "uncertainties"

    total = 0
    for line in text_lines:
        total += len(VALUE_IN_TABLE.findall(NOT_DATA.sub(" ", line)))
    return total, "numbers"


GUIDANCE = {
    "materials_key": (
        "This table is a KEY, not results. Each row is one material: a description,"
        " the short name the rest of the paper uses for it, and sometimes one"
        " supplier figure such as MFI.\n"
        "  - The short-name column is the material's NAME. It is not a property and"
        " has no value. Never produce a record whose property is a short name.\n"
        "  - Produce records ONLY for columns holding a number with a unit.\n"
        "  - Those numbers usually come from a data sheet rather than being"
        " measured here. Set method to \"from the supplier's data sheet\"."),
    "recipe": (
        "This table is a RECIPE: it says how each blend was made. Its percentages"
        " and pass counts are composition, not measurements.\n"
        "  - The ROW LABEL is the compound. The column headings are its"
        " ingredients. A row \"A25 | 75 | 25 | -\" under headings \"PE100-RC |"
        " rPE-A | rPE-B\" means A25 is made of 75% PE100-RC and 25% rPE-A. So"
        " sample_id is \"A25\" and property is \"PE100-RC content\" — never the"
        " other way round. Reporting the ingredient as the sample loses which"
        " compound the recipe was for.\n"
        "  - Some recipes have TWO label columns: a group on the left covering"
        " several rows, and the compound beside it — a \"Step\" column reading R1,"
        " R2, R3 with blank cells beneath each, and a \"Sample\" column reading U0,"
        " U25, U40. The group is not the compound; use the more specific one, and"
        " if its cell is blank take the group from the nearest row above.\n"
        "  - Produce a record for each printed amount, so the composition is"
        " recorded, and set method to \"composition\".\n"
        "  - Do not invent measured properties that the table does not print."),
    "reference": (
        "This table holds values taken from OTHER sources — the literature, or"
        " suppliers' data sheets — not measurements made in this study.\n"
        "  - Its row labels may be polymer classes such as \"PE-HD\" rather than"
        " samples of this paper.\n"
        "  - Many entries are ranges (\"0.94–0.97\") or bounds (\"≤3\"). Record them"
        " exactly as printed; never pick one end of a range.\n"
        "  - Set method to \"from another source, not measured here\"."),
}


HAS_A_DIGIT = re.compile(r"\d")

# A cell that IS a measurement, rather than one that merely contains a digit.
# The distinction matters for counting: "R-HDPE 1" is a row label and "80 °C [-]"
# is a heading, and counting either inflates the expected total — which then sets
# an output budget for rows that do not exist. Bounds ("≤3") and footnote letters
# ("0.34a") are values; both occur in the corpus.
_NUM = r"-?\d+(?:[.,]\d+)?(?:\s*[×x*]\s*10\s*[−^]?\s*-?\d+)?"
VALUE_CELL = re.compile(
    r"^\s*[<>≤≥]?\s*" + _NUM +                  # the number, possibly "1.34 × 105"
    r"(?:\s*[–—−-]\s*" + _NUM + r")?"           # a range: "0.94–0.97"
    r"(?:\s*(?:±|\+/-)\s*" + _NUM + r")?"       # its uncertainty
    r"(?:\s*[%°A-Za-z/·µ]{1,10})?"              # a unit printed in the cell,
    r"\s*$")                                    # as in "1040 ± 166 MPa"
# Scientific notation is written a dozen ways and every one of them appears in
# real tables: "1.34 × 105" (the exponent lost its superscript in extraction),
# "203.5 × 10−3", "8 × 103". Without allowing it, a whole table of molecular
# weights counts as zero values — which sets an output budget for a table the
# system thinks is empty, and produces an answer key with nothing in it.


def usable(found: list[dict], warnings: list[str], number: str) -> list[dict]:
    """Drop records that cannot be measurements, and collapse repeats.

    Both faults are things a small model does when it has been asked for more rows
    than a table contains, and both were visible on the corpus:

    * **No value.** Karaagac's four-value table produced records whose value was an
      empty string. A record with no number is not a measurement, and it survives
      every later check because the checks ask whether the value appears in the
      paper — and an empty string trivially does.

    * **The same row several times.** The Pipe Compounds recipe has three columns
      all headed "m%", so once the heading loses the part that distinguishes them
      ("PE100-RC", "rPE-A", "rPE-B") the model emits "A50 | m% | 50" three times.
      Identical records are not evidence of anything; they just inflate the count
      and make coverage look like 258%.

    Deduplication is on the whole record apart from provenance, so two genuinely
    different measurements that share a value are both kept.
    """
    kept, seen = [], set()
    empty = repeated = 0
    for record in found:
        value = str(record.get("value") or "").strip()
        if not value or not HAS_A_DIGIT.search(value):
            empty += 1
            continue
        signature = (str(record.get("sample_id") or "").strip().lower(),
                     str(record.get("property") or "").strip().lower(),
                     value,
                     str(record.get("condition") or "").strip().lower())
        if signature in seen:
            repeated += 1
            continue
        seen.add(signature)
        kept.append(record)

    if empty:
        warnings.append(f"Table {number}: dropped {empty} record(s) with no value")
        print(f"    dropped {empty} record(s) with no value")
    if repeated:
        warnings.append(f"Table {number}: dropped {repeated} repeated record(s)")
        print(f"    dropped {repeated} record(s) the model had already given")
    return kept


def prompt_table(caption: str, lines: list[str], sample_names: list[str],
                 kind: str = "results") -> str:
    """The prompt for one table.

    `lines` is either the reconstructed grid (rows of cells joined by " | ") or,
    if the grid could not be built, the raw text lines as before. The difference
    matters more than any wording here: given a flat list of text the model has to
    guess which column a number sits in, and on Gobetti's Table 3 — NDR and <Gp>,
    each at 80 °C and 23 °C — it guessed wrong for eleven of twelve samples,
    reporting the natural draw ratio as the strain hardening modulus. Those records
    passed every check, because the sample, the property and the number were all
    real. Only the pairing was wrong.
    """
    roster = "\n".join(f"  - {n}" for n in sample_names) or "  (none supplied)"
    body = "\n".join(lines)
    return f"""Below is one table taken from a scientific paper. Cells in a row are
separated by " | ", and cells line up into columns down the table. Read the column
headings from the first rows, then take each value from the column it sits under —
counting the separators, not by eye. A row may begin with an empty cell.

Watch for two layouts. Usually each row is one material and each column a property.
But some tables are the other way round: the materials run across the top as column
headings and each row is a property. The caption and the first column tell you which.

A heading can also span several columns, with a sub-heading under each. "< Gp> in
MPa" sitting over "Longitudinal" and "Circumferential" is two properties, not one.
Join them — "<Gp> Longitudinal", "<Gp> Circumferential" — so the two values can be
told apart. Reporting both as "< Gp> in MPa" gives one material two different
values for the same property and no way to know which is which.

CAPTION: {caption}

TABLE:
{body}

These are the materials named elsewhere in the paper. Use these exact names where a
row corresponds to one of them; if a row is a material not on this list, use the
row label exactly as the table prints it:
{roster}

{GUIDANCE.get(kind, "")}

Produce one record for every numeric value in the table body. A table with 11 rows
and 4 measurement columns yields 44 records. Do not produce more records than the
table has numbers — if a column holds names rather than numbers, it yields none.

For each record:
  - sample_id: the row's material
  - property: the column heading EXACTLY as printed above, including any symbol
    or subscript. Do not expand abbreviations, and do not substitute a property
    name from anywhere else.
  - value: exactly as printed in that cell — the paper's own decimal separator,
    its uncertainty, its comparator. Do not tidy it.
  - unit: the unit given in that column's heading
  - condition: only a physical measurement condition stated in the heading, such
    as a temperature or a load. Not the technique. "not_reported" if none.

Every property, value and unit must come from the table above. Nothing in these
instructions is a value to report — they describe the format, not the data.
  - location: "Table {{number}}, row {{row label}}, column {{column heading}}"

Rules:
1. Transcribe only what is printed. Never calculate, convert or fill a gap.
2. Skip header rows, unit-only rows and footnotes. Body values only.
3. If a cell is empty or a dash, omit that record entirely.
4. Output JSON only: {{"records": [ ... ]}}
"""


def extract(pdf_path: Path, doi: str = "", sample_names: list[str] | None = None,
            model: str | None = None, usage: Usage | None = None,
            paper_alias_map: dict[str, str] | None = None,
            max_tables: int = 0) -> dict:
    usage = usage or Usage()
    model = model or llm.settings.model_tables or llm.settings.model_text
    sample_names = sample_names or []
    warnings: list[str] = []

    regions = pdf_tables.find_tables(pdf_path)
    if max_tables and len(regions) > max_tables:
        warnings.append(f"PARTIAL RUN: only {max_tables} of {len(regions)} tables read")
        print(f"  PARTIAL RUN: reading only {max_tables} of {len(regions)} tables")
        regions = regions[:max_tables]
    if not regions:
        print("  no tables found in this PDF (captions are located by 'Table N')")
        return {"paper": {"doi": doi}, "source": "tables", "model": model,
                "tables": 0, "records": [], "extraction_notes": [], "usage": {}}

    print(f"  {len(regions)} table(s) found")
    records = []
    per_table = []
    for region in regions:
        if len(region.text_lines) < 2:
            warnings.append(f"Table {region.number} had no readable text")
            continue

        # Rebuild the column structure from where the words sit on the page, and
        # show the model that instead of a flat list of lines. Falls back to the
        # lines when a table has no header row to anchor columns on.
        cells = pdf_tables.grid(pdf_path, region)
        layout = [" | ".join(row) for row in cells] if len(cells) >= 2 else region.text_lines

        # Size the reply allowance by how many values the table holds, not by how
        # much text it takes to print them. A table is the one place where a small
        # prompt produces a large answer: 44 values need roughly 2,600 tokens of
        # JSON from an 800-token prompt. Sizing from the input — the sensible rule
        # everywhere else — cut every table reply short.
        # Count from the reconstructed cells where possible. Counting symbols in
        # flattened text estimated 5 values for Karaagac's table and 12 for the
        # Pipe Compounds recipe, which set budgets of 1,800 tokens — and all three
        # of those replies were cut off, losing records on top of the ones the
        # model was already padding.
        if len(cells) >= 2:
            expected_here, basis_here = count_from_grid(cells)
        else:
            expected_here, basis_here = count_expected_values(region.text_lines)
        budget = min(llm.settings.llm_max_output_tokens,
                     max(2600, int(expected_here * TOKENS_PER_RECORD * 1.3) + 800))

        # What kind of table this is changes what may be taken from it. Without
        # this the model read Karaagac's materials key as results and returned
        # twelve records from a table printing four values, treating the
        # abbreviation column ("rPP", "C") as a property.
        kind = trust.classify_table(region.caption)
        reply = llm.ask(prompt_table(region.caption, layout, sample_names, kind),
                        model=model, system=SYSTEM, stage="tables", max_tokens=budget)
        usage.add(reply)
        body = reply.as_json()
        warnings += body.get("_warnings", [])
        found = body.get("records", [])
        for record in found:
            record.setdefault("location", f"Table {region.number}")
            record["source_table"] = region.number
            record["evidence"] = record.get("location", "")
        found = usable(found, warnings, region.number)
        records += found

        # How complete was this table? Its own printed values are the yardstick.
        expected, basis = expected_here, basis_here
        coverage = (len(found) / expected) if expected else None
        per_table.append({"number": region.number, "page": region.page,
                          "values_in_table": expected, "counted_by": basis,
                          "values_extracted": len(found),
                          "coverage": round(coverage, 2) if coverage is not None else None})

        flag = "  (CUT OFF - incomplete)" if reply.was_truncated else ""
        exact = basis == "uncertainties"
        share = (f", {coverage:.0%} of the {expected} printed"
                 if coverage and exact else
                 (f", roughly {coverage:.0%} of an estimated {expected}" if coverage else ""))
        print(f"    Table {region.number} (p{region.page}): {len(found)} value(s)"
              f"{share}{flag}")

        if reply.was_truncated:
            warnings.append(f"Table {region.number}: reply hit the output limit, "
                            "values are missing")
        # A rough count over-estimates, so only complain loudly when the count is
        # exact; otherwise require a much worse shortfall before saying anything.
        elif coverage is not None and coverage < (0.75 if exact else 0.35):
            warnings.append(f"Table {region.number}: {len(found)} of "
                            f"{'' if exact else 'about '}{expected} printed values "
                            "extracted — the table was probably read badly")
        # Producing MORE values than the table prints is just as wrong as producing
        # fewer, and easier to miss because the coverage figure looks healthy. It
        # means rows repeated, or values invented. Only reported where the printed
        # count is exact, since the rough count under-estimates.
        elif exact and coverage is not None and coverage > 1.15:
            warnings.append(f"Table {region.number}: {len(found)} values extracted "
                            f"but only {expected} are printed — rows have been "
                            "repeated or invented")

    # Same normalisation as the text pass, so the two can be compared and merged.
    for record in records:
        printed = str(record.get("property", "")).strip()
        record["property_as_written"] = printed
        base, embedded = property_aliases.strip_condition(printed)
        record["property"] = property_aliases.normalise(printed, paper_alias_map)
        if embedded and str(record.get("condition", "")).strip() in ("", "not_reported"):
            record["condition"] = embedded

    total_expected = sum(t["values_in_table"] for t in per_table)
    if total_expected:
        print(f"  {len(records)} value(s) from tables in total, against about "
              f"{total_expected} printed ({len(records)/total_expected:.0%})")
    else:
        print(f"  {len(records)} value(s) from tables in total")

    return {
        "paper": {"doi": doi},
        "source": "tables",
        "model": model,
        "tables": len(regions),
        "table_coverage": per_table,
        "values_printed_in_tables": total_expected,
        "records": records,
        "extraction_notes": warnings,
        "usage": {"calls": usage.calls, "tokens": usage.prompt_tokens + usage.completion_tokens,
                  "cost_usd": round(usage.cost_usd, 6), "seconds": round(usage.seconds, 1)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract measurements from a paper's tables.")
    parser.add_argument("pdf")
    parser.add_argument("--doi", default="")
    parser.add_argument("--samples", help="a text-pass JSON file, to reuse its material list")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    problems = llm.check_config()
    if problems:
        print("Cannot run:")
        for p in problems:
            print(f"  - {p}")
        return 1

    pdf = Path(args.pdf)
    if not pdf.exists():
        print(f"ERROR: no such file: {pdf}")
        return 1

    names, alias_map = [], {}
    if args.samples:
        data = json.loads(Path(args.samples).read_text(encoding="utf-8"))
        names = [s.get("sample_name", "") for s in data.get("samples", []) if s.get("sample_name")]
        alias_map = property_aliases.build_paper_map(data.get("properties", []))
        print(f"Reusing {len(names)} material name(s) from {Path(args.samples).name}")

    print(f"PDF   : {pdf.name}")
    result = extract(pdf, doi=args.doi, sample_names=names, model=args.model,
                     paper_alias_map=alias_map)

    out = Path(args.out) if args.out else pdf.with_suffix(".table_records.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    safely.guard(main)
