"""Stage 6 — check the extraction against the paper it came from.

This is the step that turns output into evidence. Three failure modes matter, and
each needs its own check because no single one catches all three:

  altered    a value that is not actually printed in the paper
  mislinked  a real value attached to the wrong material or condition
  missed     a value in the paper that no record covers

The first and third are free: they are string searches over the source text. The
second needs a model, because judging whether a value belongs to a material is a
reading task — but it is a much easier task than extraction, so a small model can
do it, and using a different model from the one that extracted is better still.

Every record ends up with a `checks` block. Records that pass go through to the
dataset; records that fail are what a person is asked to look at. That is what
reduces human review from everything to the doubtful few.

Usage:
    python pipeline/validate.py merged.json --text paper.txt
    python pipeline/validate.py merged.json --text paper.txt --with-model
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import llm  # noqa: E402
from llm import Usage  # noqa: E402

SYSTEM = ("You verify extracted scientific data against the source text. You answer "
          "only with the JSON asked for, and you say no when unsure.")


# --- shared text handling -------------------------------------------------

import safely  # noqa: E402

def fold(text: str) -> str:
    """Comparison form: decimal commas, unicode minus and spacing all normalised."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace(",", ".").replace("−", "-").replace("–", "-")
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def numbers_in(text: str) -> list[str]:
    """Every number in a string, normalised (so '0,84' and '0.84' match)."""
    return re.findall(r"-?\d+(?:\.\d+)?", fold(text))


# --- check 0: does this material exist at all? ----------------------------

def squash(text: str) -> str:
    """Letters and digits only, lower case — so "PE100 + 5 % R-LDPE" matches
    "PE100 + 5% R-LDPE" regardless of spacing, hyphens or non-breaking spaces."""
    return re.sub(r"[^a-z0-9]", "", fold(text))


def check_material_in_source(name: str, source: str) -> bool | None:
    """False when a material's name appears nowhere in the paper.

    A small model asked to list the materials in a paper will sometimes continue a
    pattern instead of reading one: given R-HDPE 1 to R-HDPE 8 it produced R-HDPE
    10, 15, 20 ... up to 100, twenty-one materials that do not exist, and then
    attached copies of a real measurement to each. Every one of those records
    passes the value check, because the value IS in the paper — just not for that
    material. Nothing else in the pipeline could catch it.

    Checking the name against the paper text costs nothing and needs no model.
    Matching is deliberately loose: a false accusation is worse than a miss, since
    this decides whether a material is reported as fabricated.
    """
    key = squash(name)
    if len(key) < 2:
        return None                      # too short to say anything useful
    return key in squash(source)


def flag_ghost_materials(payload: dict, source: str) -> dict:
    """Mark materials that are not in the paper, and every record that uses one."""
    ghosts = set()
    for sample in payload.get("samples", []):
        name = str(sample.get("sample_name", "")).strip()
        present = check_material_in_source(name, source)
        sample.setdefault("checks", {})["name_in_source"] = present
        if present is False:
            ghosts.add(squash(name))

    affected = 0
    for record in payload.get("records", []):
        who = record.get("sample_name") or record.get("sample_id") or ""
        if squash(who) in ghosts:
            record.setdefault("checks", {})["material_in_source"] = False
            affected += 1

    return {"ghost_materials": len(ghosts), "records_affected": affected,
            "names": sorted(n for n in
                            (str(s.get("sample_name", "")).strip()
                             for s in payload.get("samples", []))
                            if squash(n) in ghosts)}


# --- check 1: is the value really in the paper? ---------------------------

def check_value_in_source(record: dict, source: str) -> bool | None:
    """False when a value does not appear in the paper at all.

    Returns None when the value has no number to look for (a qualitative record),
    because absence of evidence is not evidence of alteration.
    """
    wanted = numbers_in(record.get("value", ""))
    if not wanted:
        return None
    # The leading number is the measurement; a trailing one is usually the
    # uncertainty and is sometimes written differently in the text.
    return wanted[0] in source


# --- check 2: what did the extraction miss? -------------------------------

# A number followed by a unit is almost always a measurement worth having.
UNIT = (r"(?:g/10\s*min|cm3/10\s*min|kJ/m2|kJ/m²|g/cm3|g/cm³|g/mol|MPa|GPa|kPa|Pa·s|"
        r"°C|wt\.?%|m%|%|kg|g/10|h|min|s⁻¹|1/s|mL/g|kJ|J/g)")
# (?<![\d.-]) stops a range being split into a spurious negative: "0.805-0.812"
# must not yield "-0.812".
# (?![A-Za-z]) is essential: without it the unit "h" matches the first letter of
# the following word, so "64.1 ± 1.0 hdpe 3" reads as a missed "1.0 hours".
NUMBER_WITH_UNIT = re.compile(
    r"(?<![\d.\-])(-?\d+(?:[.,]\d+)?)\s*(" + UNIT + r")(?![A-Za-z])", re.IGNORECASE)

# Numbers that are structure, not data.
IGNORE_CONTEXT = re.compile(
    r"(?:iso|astm|din|en)\s*\d|table\s*\d|fig(?:ure)?\.?\s*\d|eq(?:uation)?\.?\s*\d|"
    r"section\s*\d|ref(?:erence)?s?\.?\s*\d|\[\d+\]|page\s*\d", re.IGNORECASE)

# A recipe or additive loading. It is real information, but it belongs to the
# material's composition rather than being a missed measurement.
COMPOSITION_CONTEXT = re.compile(
    r"masterbatch|additive|antioxidant|anti-oxidant|anti-moisture|filler|"
    r"stabilis|stabiliz|compatibilis|compatibiliz|wt%\s*(?:ldpe|pp|obc)|"
    r"%\s*wt\s*(?:ldpe|pp|obc)", re.IGNORECASE)

# Settings from the experimental section: the temperature a specimen was heated to,
# how long it was held, a cooling rate. These describe how a measurement was made,
# not a property of the material, so they are conditions rather than missed data.
PROCEDURE_CONTEXT = re.compile(
    r"cool(?:ed|ing)?|heat(?:ed|ing)?|melt(?:ed|ing)\s+at|held|kept|conditioned|"
    r"rate of|performed at|carried out at|set (?:to|at)|maintain|dried|annealed|"
    r"moulding parameters|nozzle|injection|residence|purge|flow rate|"
    r"auxiliary liquid|solvent|v/v", re.IGNORECASE)

# Front matter: journal name, volume, DOI, page numbers.
FRONT_MATTER_CHARS = 800


def find_possible_misses(source: str, records: list[dict], window: int = 60) -> list[dict]:
    """Numbers with units in the paper that no record accounts for.

    Deliberately over-inclusive: it is a list of places to look, not a verdict.
    Standards numbers, figure references and equation constants are filtered out,
    but some noise always remains — that is the right trade for not missing data.
    """
    extracted = set()
    for record in records:
        extracted.update(numbers_in(record.get("value", "")))

    folded = fold(source)
    seen, misses = set(), []
    for match in NUMBER_WITH_UNIT.finditer(folded):
        if match.start() < FRONT_MATTER_CHARS:
            continue                     # journal name, volume, DOI
        number, unit = match.group(1).replace(",", "."), match.group(2)
        if number in extracted:
            continue

        # A number inside square brackets is part of a column's unit declaration,
        # e.g. "MVR [cm3/10 min]" — the "10 min" there is not a measurement.
        open_bracket = folded.rfind("[", max(0, match.start() - 40), match.start())
        if open_bracket != -1 and "]" not in folded[open_bracket:match.start()]:
            continue

        start = max(0, match.start() - window)
        context = folded[start:match.end() + window]
        after = context[max(0, match.start() - start - 24):]
        if (IGNORE_CONTEXT.search(after) or COMPOSITION_CONTEXT.search(context)
                or PROCEDURE_CONTEXT.search(context)):
            continue

        key = (number, unit.strip())
        if key in seen:
            continue
        seen.add(key)
        misses.append({"value": number, "unit": unit.strip(),
                       "context": context.strip()[:140]})
    return misses


# --- check 3: is the value attached to the right material? ----------------

def prompt_links(batch: list[dict], source_excerpt: str) -> str:
    listing = "\n".join(
        f"{i}. material={r.get('sample_id')!r} property={r.get('property_as_written') or r.get('property')!r} "
        f"value={r.get('value')!r} unit={r.get('unit')!r} condition={r.get('condition')!r}"
        for i, r in enumerate(batch, start=1))
    return f"""Below are extracted records and the passage they came from. For each
record, say whether the passage really supports it.

PASSAGE:
{source_excerpt}

RECORDS:
{listing}

For each record answer:
  - n: the record number
  - value_ok: is this value printed in the passage for this material?
  - material_ok: does this value belong to THIS material, not another one?
  - condition_ok: is the stated condition right, or correctly marked not_reported?

Answer "false" whenever you are unsure. A wrong "true" is worse than a cautious
"false", because a person checks the false ones.

Output JSON only: {{"checks": [{{"n": 1, "value_ok": true, "material_ok": true,
"condition_ok": true}}]}}
"""


def check_links(records: list[dict], source: str, model: str | None,
                usage: Usage, batch_size: int = 12) -> int:
    """Ask a model to confirm each record against its own part of the paper."""
    model = model or llm.settings.model_verify or llm.settings.model_text
    confirmed = 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        # Give the model the region around the first record's evidence, so the
        # passage is short and relevant rather than the whole paper.
        anchor = str(batch[0].get("evidence") or batch[0].get("location") or "")
        position = source.find(anchor[:60]) if anchor else -1
        excerpt = (source[max(0, position - 1500):position + 2500] if position >= 0
                   else source[:4000])

        try:
            reply = llm.ask(prompt_links(batch, excerpt), model=model,
                            system=SYSTEM, stage="verify")
        except llm.LLMError as e:
            print(f"    verification batch failed, leaving unchecked: {e}")
            continue
        usage.add(reply)
        answers = {a.get("n"): a for a in reply.as_json().get("checks", [])}
        for i, record in enumerate(batch, start=1):
            answer = answers.get(i)
            if not answer:
                continue
            record.setdefault("checks", {})
            record["checks"]["value_confirmed"] = bool(answer.get("value_ok"))
            record["checks"]["material_confirmed"] = bool(answer.get("material_ok"))
            record["checks"]["condition_confirmed"] = bool(answer.get("condition_ok"))
            if all(record["checks"].get(k) for k in
                   ("value_confirmed", "material_confirmed", "condition_confirmed")):
                confirmed += 1
        print(f"    verified {min(start + batch_size, len(records))}/{len(records)}")
    return confirmed


# --- orchestration --------------------------------------------------------

def check_outliers(records: list[dict], factor: float = 5.0) -> int:
    """Flag values wildly unlike the others for the same property.

    A chemist notices instantly that one density reads 9.6 where the rest read
    0.95; none of the other checks do, because 9.6 might well appear somewhere in
    the paper. Comparing each value against the median for its property catches
    misread decimal points, wrong columns and confused units.

    The median is used rather than the mean so that the outliers do not hide
    themselves by dragging the average towards them. Properties with fewer than
    four values are skipped: there is no "typical" to compare against.
    """
    # Grouped by property and unit only. Adding the condition seems more correct —
    # a quantity measured at 23 °C and at 80 °C has two different ranges — but it
    # was tried and made this check worse: conditions are recorded inconsistently,
    # so the groups fragment below the minimum size and most are skipped.
    #
    # This check also cannot find a systematic column shift, where a third of the
    # values in a group belong to a different quantity. Then the "outliers" are too
    # numerous to be outliers. That failure is caught instead by the conflict check
    # in combine.py, which notices one material holding two values for one property.
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("value_number") is None:
            continue
        groups[(str(record.get("property", "")).lower(),
                str(record.get("unit", "")).lower())].append(record)

    flagged = 0
    for (prop, _unit), group in groups.items():
        if len(group) < 4:
            continue
        numbers = sorted(abs(r["value_number"]) for r in group if r["value_number"])
        if not numbers:
            continue
        median = numbers[len(numbers) // 2]
        if median == 0:
            continue
        for record in group:
            value = abs(record["value_number"])
            if value and (value > median * factor or value < median / factor):
                record.setdefault("checks", {})["plausible_magnitude"] = False
                record["outlier_note"] = (f"{record['value_number']:g} against a typical "
                                          f"{median:g} for {prop}")
                flagged += 1
    return flagged


def doubtful(record: dict) -> bool:
    """Records worth spending a model call on.

    Verifying everything costs a lot and tells us little about records that already
    passed the free checks and were found by both passes. The doubt is concentrated
    in records whose value could not be located, that only one pass saw, or that
    have no supporting quote.
    """
    checks = record.get("checks") or {}
    if checks.get("value_in_source") is False:
        return True
    if int(record.get("n_models") or 1) < 2:
        return True
    if not str(record.get("evidence") or record.get("location") or "").strip():
        return True
    return False


def validate(payload: dict, source: str, with_model: bool = False,
             model: str | None = None, verify_all: bool = False,
             verify_limit: int = 0) -> dict:
    records = payload.get("records", [])
    usage = Usage()

    print("  check 0 — does every material actually appear in the paper?")
    ghosts = flag_ghost_materials(payload, source)
    if ghosts["ghost_materials"]:
        print(f"    {ghosts['ghost_materials']} material name(s) appear nowhere in the "
              f"paper — {ghosts['records_affected']} record(s) affected")
        print(f"    {', '.join(ghosts['names'][:6])}"
              f"{'…' if len(ghosts['names']) > 6 else ''}")
    else:
        print(f"    all {len(payload.get('samples', []))} material(s) found in the text")

    print("  check 1 — is every value printed in the paper?")
    altered = 0
    for record in records:
        result = check_value_in_source(record, fold(source))
        record.setdefault("checks", {})
        if result is None:
            record["checks"]["value_in_source"] = None
        else:
            record["checks"]["value_in_source"] = result
            if not result:
                altered += 1
    print(f"    {len(records) - altered}/{len(records)} found in the source; "
          f"{altered} not found")

    print("  check 2 — is any value wildly unlike the others for its property?")
    outliers = check_outliers(records)
    print(f"    {outliers} value(s) far from the typical value for their property")

    print("  check 3 — what does the extraction not cover?")
    misses = find_possible_misses(source, records)
    print(f"    {len(misses)} number(s) with units in the paper are not in any record")

    if with_model:
        print("  check 4 — is each value attached to the right material?")
        to_check = records if verify_all else [r for r in records if doubtful(r)]
        if verify_limit:
            to_check = to_check[:verify_limit]
        if verify_all:
            print(f"    checking all {len(to_check)} record(s)")
        else:
            print(f"    checking the {len(to_check)} doubtful record(s) of {len(records)} "
                  f"— the rest passed the free checks and were found twice")
        confirmed = check_links(to_check, source, model, usage)
        print(f"    {confirmed}/{len(to_check)} fully confirmed, "
              f"${usage.cost_usd:.4f}")
    else:
        print("  check 4 — skipped (pass --with-model to run it)")

    flagged = sum(1 for r in records
                  if any(v is False for v in (r.get("checks") or {}).values()))

    payload["records"] = records
    payload["validation"] = {
        "records": len(records),
        "ghost_materials": ghosts["ghost_materials"],
        "records_on_ghost_materials": ghosts["records_affected"],
        "value_not_in_source": altered,
        "possible_misses": len(misses),
        "implausible_values": outliers,
        "flagged_for_review": flagged,
        "model_verified": bool(with_model),
        "missed_candidates": misses[:200],
        "usage": {"calls": usage.calls, "cost_usd": round(usage.cost_usd, 6)},
    }
    print(f"\n  {flagged} record(s) flagged for a person to look at "
          f"({len(records) - flagged} passed everything)")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Check extracted records against the paper.")
    parser.add_argument("merged", help="merged.json from combine.py")
    parser.add_argument("--text", required=True, help="the paper's plain text")
    parser.add_argument("--with-model", action="store_true",
                        help="also run the material/condition check (costs tokens)")
    parser.add_argument("--verify-all", action="store_true",
                        help="check every record, not only the doubtful ones")
    parser.add_argument("--verify-limit", type=int, default=0,
                        help="check at most N records — for a quick trial")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    merged_path, text_path = Path(args.merged), Path(args.text)
    for path in (merged_path, text_path):
        if not path.exists():
            print(f"ERROR: no such file: {path}")
            return 1
    if args.with_model:
        problems = llm.check_config()
        if problems:
            print("Cannot run the model check:")
            for p in problems:
                print(f"  - {p}")
            return 1

    payload = json.loads(merged_path.read_text(encoding="utf-8"))
    source = text_path.read_text(encoding="utf-8")
    print(f"Records : {len(payload.get('records', []))}")
    print(f"Source  : {text_path.name} ({len(source):,} characters)\n")

    result = validate(payload, source, with_model=args.with_model, model=args.model,
                      verify_all=args.verify_all, verify_limit=args.verify_limit)
    out = Path(args.out) if args.out else merged_path.with_suffix(".validated.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    safely.guard(main)
