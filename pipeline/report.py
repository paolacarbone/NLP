"""The state of the whole corpus — every paper, every time.

    python pipeline/report.py

This is the only place results should be quoted from, and it exists to make one
particular mistake impossible.

The project's original failure was not a bug. A keep-rule was designed by studying
the Gobetti paper, measured on Gobetti, scored 100% precision, and adopted. It then
returned 4 records on the next paper and 0 on the one after — because Gobetti is
the only paper in the corpus whose prose restates its tables, and that coincidence
was the one thing the rule depended on.

The failure was structural: one paper was the only thing that could be measured,
so it silently became the thing being optimised. Anything that reports a single
number invites that again — and it kept happening afterwards, in reporting rather
than in code, because a number from one paper is always available and an honest
corpus figure usually is not.

So this tool will not produce one. It lists all ten papers, states plainly what has
and has not been measured, and withholds the aggregate until enough of the corpus
is covered. "Unmeasured" is a valid, final answer here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import roster  # noqa: E402
import trust  # noqa: E402
from backend import pdf_tables  # noqa: E402

# Below this share of the corpus, no overall figure is printed. Two papers out of
# ten produced "83% recall" earlier in this project, which read as a result for the
# system and was a result for two papers.
ENOUGH = 0.6


import safely  # noqa: E402

def safe(doi: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(doi)).strip("_")


def canon(name) -> str:
    text = re.sub(r"\s+", " ", str(name or "").lower().strip())
    found = re.fullmatch(r"(?:r-)?hdpe\s*(\d+|im)", text)
    return f"r-hdpe {found.group(1)}" if found else text


def number(value) -> str:
    found = re.search(r"-?\d+[.,]?\d*", str(value or ""))
    return found.group(0).replace(",", ".") if found else ""


def survey() -> list[dict]:
    dois = {k: v for k, v in json.loads(
        (ROOT / "corpus" / "dois.json").read_text(encoding="utf-8")).items()
        if not k.startswith("_") and isinstance(v, str)}

    rows = []
    for pdf in sorted((ROOT / "corpus" / "test_pdfs").glob("*.pdf")):
        doi = dois.get(pdf.stem, pdf.stem)
        folder = ROOT / "experiments" / safe(doi)
        regions = pdf_tables.find_tables(pdf)
        kinds = [trust.classify_table(r.caption) for r in regions]

        key_path = ROOT / "experiments" / "gold_standard" / f"key_{safe(doi)}.json"
        key = set()
        if key_path.exists():
            key = {(canon(r["sample_name"]), number(r["value"]))
                   for r in json.loads(key_path.read_text(encoding="utf-8"))["records"]}

        found: set[tuple[str, str]] = set()
        records = 0
        for name in ("merged.json", "table_records.json"):
            path = folder / name
            if not path.exists():
                continue
            blob = json.loads(path.read_text(encoding="utf-8"))
            got = blob.get("records", []) if isinstance(blob, dict) else blob
            records = max(records, len(got))
            found |= {(canon(r.get("sample_id")), number(r.get("value"))) for r in got}
            break

        rows.append({
            "paper": pdf.stem,
            "tables": len(regions),
            "results_tables": sum(1 for k in kinds if k == trust.RESULTS),
            "roster": len(roster.from_tables(pdf)["names"]),
            "extracted": bool(records),
            "records": records,
            "key": len(key),
            "hits": count_hits(found, key) if key else 0,
            # Values the extractor produced for a results table that the table does
            # not print. Recall alone hides this: Karaagac's key table prints four
            # values and the extractor returned twelve, inventing properties called
            # "rPP" and "C" — which are sample abbreviations, not properties. A
            # paper can score 100% recall while two thirds of its records are junk.
            "extra": count_extra(found, key) if key else 0,
        })
    return rows


def count_extra(found: set, key: set) -> int:
    matched = set()
    for name, value in key:
        for pair in found:
            if pair[1] == value and (pair[0] == name
                                     or (name and pair[0].startswith(name))
                                     or (pair[0] and name.startswith(pair[0]))):
                matched.add(pair)
    return max(0, len(found) - len(matched))


def count_hits(found: set, key: set) -> int:
    """How many of the key's values were recovered.

    Exact on the number, forgiving on the name, because a long name can be split
    across two grid rows and only the first line becomes the label. Karaagac's
    materials key prints "Recycled extrusion blow molded PE-HD from | detergent
    bottle bodies" as two rows; the model reads them as one name and the key keeps
    only the first, so an exact comparison scored two identical records as a miss
    and the paper reported 50% when it had found everything.

    The number still has to match exactly, so this cannot turn a wrong value into
    a hit — only a differently-truncated name into the match it already was.
    """
    hits = 0
    for name, value in key:
        for got_name, got_value in found:
            if got_value != value:
                continue
            if got_name == name or (name and got_name.startswith(name)) \
                    or (got_name and name.startswith(got_name)):
                hits += 1
                break
    return hits


def main() -> int:
    rows = survey()
    print(f"{'paper':<44}{'tbl':>4}{'res':>4}{'roster':>7}"
          f"{'records':>9}{'key':>5}{'recall':>8}{'not in table':>14}")
    print("-" * 96)
    for r in rows:
        if not r["extracted"]:
            recall, records, extra = "not run", "—", "—"
        elif not r["key"]:
            recall, records, extra = "no key", str(r["records"]), "—"
        else:
            recall = f"{r['hits'] / r['key']:.0%}"
            records, extra = str(r["records"]), str(r["extra"])
        print(f"  {r['paper'][:42]:<44}{r['tables']:>4}{r['results_tables']:>4}"
              f"{r['roster']:>7}{records:>9}{r['key'] or '—':>5}{recall:>8}{extra:>14}")

    scored = [r for r in rows if r["extracted"] and r["key"]]
    have_key = [r for r in rows if r["key"]]
    print(f"\n  {len(rows)} papers. "
          f"{sum(1 for r in rows if r['extracted'])} extracted, "
          f"{len(have_key)} with an answer key, {len(scored)} scored.")

    print("\n  Coverage")
    print(f"    papers with a results table          {sum(1 for r in rows if r['results_tables']):>3} of {len(rows)}")
    print(f"    papers printing a roster in a table  {sum(1 for r in rows if r['roster']):>3} of {len(rows)}")
    print(f"    papers with no tables at all         {sum(1 for r in rows if not r['tables']):>3} of {len(rows)}")

    if len(scored) >= ENOUGH * len(have_key) and scored:
        hits = sum(r["hits"] for r in scored)
        total = sum(r["key"] for r in scored)
        extra = sum(r["extra"] for r in scored)
        print(f"\n  Recall across {len(scored)} scored paper(s): "
              f"{hits} of {total} printed table values ({hits / total:.0%})")
        print(f"  {extra} value(s) produced that the results tables do not print — "
              f"these are prose\n  records on papers where both were extracted, and "
              f"over-extraction where they are not.")
    else:
        print(f"\n  NO OVERALL FIGURE.")
        print(f"  {len(scored)} of {len(have_key)} papers with an answer key have been")
        print("  extracted. A number from that few papers describes those papers, not")
        print("  the system — which is exactly how a rule that scored 100% on one paper")
        print("  came to return 0 on six of ten. Run the rest first:")
        print("\n      python pipeline/run_tables.py --go")
        missing = [r["paper"][:56] for r in rows if r["key"] and not r["extracted"]]
        for name in missing:
            print(f"        needs running: {name}")

    print("\n  tbl = tables found   res = of those, results tables")
    print("  key = values the paper's results tables print")
    return 0


if __name__ == "__main__":
    safely.guard(main)
