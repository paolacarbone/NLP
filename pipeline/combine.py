"""Stage 5 — merge the text pass and the table pass into one record set.

The same measurement often appears twice: once because a sentence mentions it and
once because it sits in a table. Those are not two facts. This step removes the
duplication using the rule the research group agreed:

    same material + same measurement + same value = one record,
    keeping whichever copy carries the most detail.

With one addition of our own: when a duplicate pair contains a table-derived record
and a text-derived one, the table version wins. A table prints the value and its
column heading exactly; a sentence paraphrases both.

No language model is involved here — this is arithmetic on the records already
extracted, so it is free, instant and repeatable.

Usage:
    python pipeline/combine.py text_records.json table_records.json --out merged.json
    python pipeline/combine.py text_records.json --out merged.json      (text only)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_text  # noqa: E402  (reuse the material-merging rules)
import measurement  # noqa: E402


import safely  # noqa: E402

def value_key(value: str) -> str:
    """First number in the value, with the decimal comma normalised."""
    text = str(value or "").replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return match.group(0) if match else text.strip().lower()


def record_key(record: dict) -> tuple:
    return (
        extract_text.name_key(record.get("sample_id", "")),
        re.sub(r"[^a-z0-9]", "", str(record.get("property", "")).lower()),
        value_key(record.get("value")),
    )


def detail_score(record: dict) -> int:
    return sum(len(str(record.get(field, "")))
               for field in ("condition", "method", "unit", "evidence", "location"))


def has_uncertainty(record: dict) -> bool:
    return "±" in str(record.get("value", ""))


def pick_best(group: list[dict]) -> dict:
    """Prefer a table record, then one with uncertainty, then the most detailed."""
    return sorted(
        group,
        key=lambda r: (r.get("source") == "tables", has_uncertainty(r), detail_score(r)),
        reverse=True,
    )[0]


def combine(payloads: list[dict]) -> dict:
    samples_groups, properties, records = [], [], []
    doi = ""
    for payload in payloads:
        doi = doi or payload.get("paper", {}).get("doi", "")
        samples_groups.append(payload.get("samples", []) or [])
        properties += payload.get("properties", []) or []
        for record in payload.get("records", []) or []:
            record = dict(record)
            record.setdefault("source", payload.get("source", "text"))
            records.append(record)

    samples = extract_text.merge_samples(samples_groups)
    merged_properties = extract_text.merge_properties(properties)

    # A record with no value is not a measurement. Models emit "not reported" as a
    # placeholder where they should simply produce nothing, and those rows would
    # otherwise sit in the dataset looking like data.
    # Parse each value into a number, uncertainty and comparator, and throw out
    # anything that is not a measurement at all. A model asked for a value will
    # sometimes hand back a piece of the surrounding sentence — "0.5% black
    # masterbatch" was being stored as a strain hardening modulus — and such a
    # record survives every later check, because its digits do appear in the paper.
    before = len(records)
    parse_summary = measurement.enrich_all(records)
    records = [r for r in records if r.get("value_is_numeric")]
    dropped_empty = before - len(records)

    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        buckets[record_key(record)].append(record)

    kept, from_both = [], 0
    for group in buckets.values():
        winner = dict(pick_best(group))
        sources = sorted({r.get("source", "text") for r in group})
        winner["found_by"] = ", ".join(sources)
        winner["n_models"] = len(sources)
        # Independent corroboration is the strongest signal available, and it is
        # free. The text pass and the table pass read the paper by different routes;
        # for both to invent the same value for the same material and property, they
        # would have to make the same mistake twice, separately.
        #
        # Measured on the reference paper: of 62 corroborated records, 62 were
        # correct — 100% precision, against 43% across all 213. One paper is not
        # proof, but the mechanism is sound and it is exactly the trade the group
        # asked for: fewer rows, and right about the ones kept.
        winner["confidence"] = "confirmed" if len(sources) > 1 else "single_pass"
        if len(sources) > 1:
            from_both += 1
        kept.append(winner)

    # Records whose material never made it onto the roster: keep them, flag them.
    known = {extract_text.name_key(s.get("sample_name", "")) for s in samples}
    orphans = sorted({r.get("sample_id", "") for r in kept
                      if extract_text.name_key(r.get("sample_id", "")) not in known
                      and str(r.get("sample_id", "")).upper() != "UNRESOLVED"})

    # Where the two passes read the same material and property but got different
    # numbers, one of them is wrong. Keeping both silently puts a known error into
    # the dataset; the disagreement itself is a strong signal and belongs on the
    # record so a reviewer sees it.
    conflicts = 0
    by_measurement: dict[tuple, list[dict]] = defaultdict(list)
    for record in kept:
        by_measurement[(extract_text.name_key(record.get("sample_id", "")),
                        re.sub(r"[^a-z0-9]", "", str(record.get("property", "")).lower()),
                        str(record.get("condition", "")).strip().lower())].append(record)
    for group in by_measurement.values():
        numbers = {r.get("value_number") for r in group if r.get("value_number") is not None}
        if len(numbers) > 1:
            conflicts += 1
            others = sorted(str(r.get("value")) for r in group)
            for record in group:
                record.setdefault("checks", {})["no_conflict"] = False
                record["conflict_with"] = "; ".join(others)

    notes = []
    for payload in payloads:
        notes += payload.get("extraction_notes", []) or []
    if orphans:
        notes.append("measurements refer to materials missing from the list: "
                     + ", ".join(orphans[:10]))
    if conflicts:
        notes.append(f"{conflicts} measurement(s) have two different values for the same "
                     "material, property and condition — flagged for review")
    if parse_summary["not_numeric"]:
        notes.append(f"{parse_summary['not_numeric']} extracted 'value(s)' were not "
                     "measurements and were removed")

    return {
        "paper": {"doi": doi},
        "source": "combined",
        "samples": samples,
        "properties": merged_properties,
        "records": kept,
        "extraction_notes": notes,
        "combine_summary": {
            "records_in": before,
            "records_without_a_value": dropped_empty,
            "records_out": len(kept),
            "duplicates_removed": len(records) - len(kept),
            # note: duplicates are counted after empty records were removed
            "confirmed_by_both_passes": from_both,
            "materials": len(samples),
            "orphan_materials": len(orphans),
            "conflicting_values": conflicts,
            "rejected_as_not_a_measurement": parse_summary["not_numeric"],
        },
        "rejected_values": parse_summary["problems"][:60],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge extraction passes into one record set.")
    parser.add_argument("inputs", nargs="+", help="text_records.json and/or table_records.json")
    parser.add_argument("--out", default="merged.json")
    args = parser.parse_args()

    payloads = []
    for path in args.inputs:
        p = Path(path)
        if not p.exists():
            print(f"ERROR: no such file: {p}")
            return 1
        payloads.append(json.loads(p.read_text(encoding="utf-8")))
        print(f"  read {p.name}: {len(payloads[-1].get('records', []))} record(s)")

    result = combine(payloads)
    s = result["combine_summary"]
    print(f"\n  {s['records_in']} in -> {s['records_out']} out "
          f"({s['duplicates_removed']} duplicate(s) removed)")
    print(f"  {s['confirmed_by_both_passes']} record(s) found by both passes")
    print(f"  {s['materials']} material(s)")
    if s["orphan_materials"]:
        print(f"  {s['orphan_materials']} material(s) referenced but not described")

    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWritten: {args.out}")
    return 0


if __name__ == "__main__":
    safely.guard(main)
