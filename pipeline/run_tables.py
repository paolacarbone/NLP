"""Run only the table stage, over the whole corpus.

    python pipeline/run_tables.py            # see the plan
    python pipeline/run_tables.py --go       # run it
    python pipeline/run_tables.py --go --only "Pipe" "Assessment"

The answer keys in experiments/gold_standard are built from tables, so scoring the
extractor against them needs only the table stage. That matters because the text
pass costs about two hours a paper on a local model and the table pass costs one
to three calls — the difference between measuring the corpus overnight and
measuring it over a week.

The roster comes from the paper's own tables (see roster.py), so this does not
depend on the text pass having run first. Where a paper prints no roster, the
table pass is given nothing and has to use the row labels as printed, which is
what it should do anyway.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import extract_tables  # noqa: E402
import llm  # noqa: E402
import roster  # noqa: E402
from backend import pdf_tables  # noqa: E402


def safe_name(doi: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(doi)).strip("_") or "unknown"


def load_dois() -> dict:
    path = ROOT / "corpus" / "dois.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_") and isinstance(v, str)}


def plan(folder: Path, only, skip) -> list[dict]:
    dois = load_dois()
    out = []
    for pdf in sorted(folder.glob("*.pdf")):
        if only and not any(o.lower() in pdf.stem.lower() for o in only):
            continue
        if skip and any(s.lower() in pdf.stem.lower() for s in skip):
            continue
        doi = dois.get(pdf.stem, pdf.stem)
        # Surveying happens before any model call, so one unreadable file here used
        # to end the batch before it started — and a folder of twenty papers with
        # one bad download in it is the ordinary case, not the exotic one. A file
        # that will not open is reported and skipped; the other nineteen still run.
        try:
            regions = pdf_tables.find_tables(pdf)
            names = roster.from_tables(pdf)
        except Exception as e:                               # noqa: BLE001
            print(f"  SKIPPED {pdf.name}: cannot be read as a PDF "
                  f"({type(e).__name__}). The file is empty, truncated, or not a "
                  f"PDF — try downloading it again.")
            continue
        out.append({
            "pdf": pdf, "doi": doi, "tables": len(regions),
            "roster": len(names["names"]),
            "sources": names["sources"],
            "done": (ROOT / "experiments" / safe_name(doi) / "table_records.json").exists(),
        })
    return out


def repair_sample_ids(records: list[dict], grids: dict) -> int:
    """Attribute a value to the material whose row actually prints it.

    A table with a group column and a sample column beside it — Root causes has
    "Step" reading R1, R2, R3 over a "Sample" column reading U0, U25, U40 —
    tempts the model into reporting the group. Five different BPE contents came
    back all attributed to "R1", which is five wrong materials from a table that
    had been read correctly.

    This is not a guess. The record cites a row, and the grid is the table, so
    both candidates can be looked up: if the value matches the cell in the cited
    row and does NOT match the cell in the row named by sample_id, the citation is
    the better identity and sample_id is corrected to it. Where both match, or
    neither does, nothing is changed and the usual checks flag it.
    """
    import check_tables as C

    fixed = 0
    for record in records:
        match = C.LOCATION.match(" ".join(str(record.get("location") or "").split()))
        if not match:
            continue
        number, cited_row, column = match.groups()
        grid = grids.get(number)
        sample = str(record.get("sample_id") or "").strip()
        if not grid or not cited_row.strip() or cited_row.strip() == sample:
            continue

        claimed = C.numbers(record.get("value"))
        if not claimed:
            continue
        # The cited column is not always right either — after the prompt was
        # corrected the model cited the right row but "column Sample" for a BPE
        # content. The record's own `property` is the better name for the column.
        prop = str(record.get("property") or "").strip()
        here = C._cell(grid, cited_row, column)
        if not C.is_a_value(here) and prop:
            here, column = C._cell(grid, cited_row, prop), prop
        there = C._cell(grid, sample, column)
        matches_here = C.is_a_value(here) and C.same_number(claimed[0], C.numbers(here)[0])
        matches_there = (C.is_a_value(there)
                         and C.same_number(claimed[0], C.numbers(there)[0]))
        if matches_here and not matches_there:
            record["sample_id_original"] = sample
            record["sample_id"] = cited_row.strip()
            fixed += 1
    return fixed


def finish(item: dict, out_dir: Path, *payloads: dict) -> None:
    """Validate the table records and put them in the database.

    The same stages run.py uses, minus the text pass. Everything a record needs to
    stand on its own is already present: the sample name, the property, the value
    and the cell it came from. Nothing here depends on the prose having been read.

    It writes merged.json, which run.py also writes — and run.py puts prose records
    there too. So this is destructive to work this stage cannot reproduce, and on
    the RSC paper it was: that paper has no tables, its two records came from the
    text pass, and `--load` replaced them with the empty table result. A stage that
    only produces table records must not be able to delete text ones.
    """
    import subprocess

    import check_tables
    import combine as combine_stage
    import trust
    import validate as validate_stage

    paper_text = (out_dir / "paper.txt")
    if not paper_text.exists():
        import fitz
        with fitz.open(item["pdf"]) as doc:
            paper_text.write_text("".join(p.get_text() for p in doc), encoding="utf-8")
    source = paper_text.read_text(encoding="utf-8")

    merged = combine_stage.combine(list(payloads))
    kinds = {str(r.number): trust.classify_table(r.caption)
             for r in pdf_tables.find_tables(item["pdf"])}
    names = trust.check_names([r.get("sample_id") for r in merged["records"]], source)

    # Every table record cites a cell, and the grid is that table, so the claim can
    # simply be looked up. Nothing is accepted without a human unless its value
    # matches the cell it names.
    #
    # This is the requirement: missing records are acceptable, wrong ones are not,
    # and anything uncertain must be visibly flagged rather than quietly trusted.
    # Before this check, 238 records were marked "no human needed" and measurement
    # put that bucket between 67% and 85% correct — so roughly one in five carried
    # no warning and was wrong.
    grids = check_tables.grids_for(item["pdf"])

    corrected = repair_sample_ids(merged["records"], grids)
    if corrected:
        print(f"  {corrected} record(s) re-attributed to the material the table "
              f"actually puts the value against")

    kept, thrown = [], 0
    tally = {check_tables.AGREES: 0, check_tables.DISAGREES: 0, check_tables.UNRESOLVED: 0}
    for record in merged["records"]:
        verdict, why = trust.decide(record, names, kinds)
        if verdict == trust.REJECT:
            thrown += 1
            continue

        cell, detail = check_tables.verify(record, grids)
        tally[cell] += 1
        record["cell_check"] = cell
        if cell == check_tables.DISAGREES:
            verdict, why = trust.REVIEW, detail
        elif cell == check_tables.UNRESOLVED and verdict == trust.ACCEPT:
            verdict, why = trust.REVIEW, f"not checked against the table — {detail}"

        record["trust"], record["trust_reason"] = verdict, why
        kept.append(record)
    merged["records"] = kept
    print(f"  {len(kept)} kept, {thrown} rejected — sample named nowhere in the paper")
    print(f"  against the printed table: {tally[check_tables.AGREES]} confirmed, "
          f"{tally[check_tables.DISAGREES]} disagree, "
          f"{tally[check_tables.UNRESOLVED]} could not be checked")

    # The text pass normally supplies the materials; without it they have to come
    # from the records themselves. Every kept record names a sample that the paper
    # prints, so the set of those names IS the roster — and without it the database
    # gets measurements attached to nothing.
    if not merged.get("samples"):
        printed = roster.from_tables(item["pdf"])["where"]
        seen: dict[str, dict] = {}
        for record in kept:
            name = str(record.get("sample_id") or "").strip()
            if name and name not in seen:
                seen[name] = {
                    "sample_name": name,
                    "source": printed.get(name, "named in a table"),
                    "description": "",
                }
        merged["samples"] = list(seen.values())
        print(f"  {len(seen)} material(s), taken from the tables that name them")

    # Carry over any record this stage cannot make. A prose record already on disk
    # is evidence from a pass that is not running now, so overwriting it destroys
    # work rather than refreshing it.
    # Only what this run genuinely cannot produce. Carrying over by source alone
    # duplicated stale work: once --load began reading text_records.json directly,
    # the old prose records were re-added on top of the freshly evaluated ones, and
    # the two the RSC paper kept were prompt-leakage artefacts ("free volume > 0")
    # from a build whose bugs had since been fixed. Preserving evidence is right;
    # preserving a superseded copy of it is not.
    produced = {r.get("source") for r in merged["records"] if r.get("source")}
    existing = out_dir / "merged.json"
    if existing.exists():
        try:
            previous = json.loads(existing.read_text(encoding="utf-8"))
            others = [r for r in previous.get("records", [])
                      if r.get("source") and r.get("source") not in produced]
        except (json.JSONDecodeError, AttributeError):
            others = []
        if others:
            merged["records"] = merged["records"] + others
            print(f"  kept {len(others)} record(s) from a pass not run here "
                  f"({', '.join(sorted({r['source'] for r in others}))})")

    existing.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    validated = validate_stage.validate(merged, source, with_model=False)
    final = out_dir / "validated.json"
    final.write_text(json.dumps(validated, indent=2, ensure_ascii=False), encoding="utf-8")

    outcome = subprocess.run(
        [sys.executable, str(ROOT / "app" / "scripts" / "load_from_pipeline.py"),
         str(final), "--doi", item["doi"], "--pdf", str(Path(item["pdf"]).resolve()),
         "--replace"], cwd=ROOT / "app")
    if outcome.returncode != 0:
        print("  loading failed — the results are still on disk")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--force", action="store_true", help="redo papers already done")
    parser.add_argument("--folder", default=str(ROOT / "corpus" / "test_pdfs"))
    parser.add_argument("--only", nargs="+", metavar="TEXT")
    parser.add_argument("--skip", nargs="+", metavar="TEXT")
    parser.add_argument("--load", action="store_true",
                        help="validate and load into the database as well")
    args = parser.parse_args()

    items = plan(Path(args.folder), args.only, args.skip)
    if not items:
        print("Nothing matched.")
        return 1

    print(f"{'paper':<46}{'tables':>7}{'roster':>8}  status")
    print("-" * 78)
    for item in items:
        status = "done" if item["done"] else ("no tables" if not item["tables"] else "to run")
        print(f"  {item['pdf'].stem[:44]:<46}{item['tables']:>7}{item['roster']:>8}  {status}")

    # --load on a paper already extracted validates and loads what is on disk
    # rather than paying for the extraction again. Re-running a model to move
    # records into a database would be an expensive way to copy a file.
    if args.load and not args.force:
        ready = [i for i in items if i["done"]]
        failed = []
        for item in ready:
            out_dir = ROOT / "experiments" / safe_name(item["doi"])
            print("=" * 78)
            print(item["pdf"].stem[:74])
            try:
                # Both passes, where both have run. The text pass had already been
                # run on five papers and its output was sitting in text_records.json
                # unused, because this stage only ever read the table file — 1,456
                # extracted prose records that had been paid for and never merged,
                # never trust-checked, and never reported. Loading only half of what
                # is on disk is not a cheaper run, it is a quieter one.
                payloads = []
                for name in ("table_records.json", "text_records.json"):
                    path = out_dir / name
                    if path.exists():
                        payloads.append(json.loads(path.read_text(encoding="utf-8")))
                if not payloads:
                    raise FileNotFoundError(f"no extracted records in {out_dir}")
                if len(payloads) > 1:
                    print(f"  loading both passes: "
                          f"{sum(len(p.get('records', [])) for p in payloads)} raw record(s)")
                finish(item, out_dir, *payloads)
            except Exception as e:                           # noqa: BLE001
                failed.append(item["pdf"].stem[:50])
                print(f"  SKIPPED: {type(e).__name__}: {e}")
        if failed:
            print(f"\n{len(failed)} paper(s) could not be loaded:")
            for name in failed:
                print(f"    {name}")
        if ready and not any(i["tables"] and not i["done"] for i in items):
            print(f"\n{len(ready)} paper(s) validated and loaded from what was already "
                  f"extracted.\n  python pipeline/report.py")
            return 0

    todo = [i for i in items if i["tables"] and (args.force or not i["done"])]
    calls = sum(i["tables"] for i in todo)
    print(f"\n  {len(todo)} paper(s) to run, about {calls} model call(s).")
    empty = [i for i in items if not i["tables"]]
    if empty:
        print(f"  {len(empty)} paper(s) have no tables — nothing for this stage to do,")
        print("  which is a fact about the paper, not a failure:")
        for i in empty:
            print(f"      {i['pdf'].stem[:60]}")

    if not args.go:
        print("\nNothing run. Add --go to start.")
        return 0
    if not todo:
        print("\nEverything already done. Use --force to redo.")
        return 0

    problems = llm.check_config()
    if problems:
        print("\nCannot run:")
        for p in problems:
            print(f"  - {p}")
        return 1

    print(f"\nModel: {llm.settings.model_tables or llm.settings.model_text}\n")
    for item in todo:
        started = time.monotonic()
        out_dir = ROOT / "experiments" / safe_name(item["doi"])
        out_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print(item["pdf"].stem[:74])
        if item["sources"]:
            print(f"  roster from {', '.join(item['sources'])}: {item['roster']} material(s)")
        else:
            print("  no roster printed in any table — row labels used as they appear")
        try:
            payload = extract_tables.extract(
                item["pdf"], doi=item["doi"],
                sample_names=roster.from_tables(item["pdf"])["names"])
        except Exception as e:                                   # noqa: BLE001
            print(f"  FAILED: {e}")
            continue
        (out_dir / "table_records.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        elapsed = round(time.monotonic() - started)
        print(f"  -> {len(payload.get('records', []))} value(s) in "
              f"{elapsed // 60}m {elapsed % 60}s")
        if args.load:
            try:
                finish(item, out_dir, payload)
            except Exception as e:                           # noqa: BLE001
                # The extraction is on disk and is the expensive part. A failure
                # here must not take the rest of the batch with it, nor make it
                # look as though this paper produced nothing.
                print(f"  extracted, but could not be validated or loaded: "
                      f"{type(e).__name__}: {e}")
                print(f"  the records are in {out_dir / 'table_records.json'} — "
                      f"re-run with --load to try again")

    print("\nNow score them:")
    print("  python pipeline/check_tables.py     # every value against its own cell")
    print("  python pipeline/rescore.py          # against the answer keys")
    return 0


def run_reporting_failures() -> int:
    """main(), but a fault prints something the person running it can act on.

    Whoever runs this is often not whoever wrote it, and a stack trace tells them
    nothing except that something is broken — while hiding the fact that matters,
    which is that the model work is already on disk and re-running will not repeat
    it. One paper failing must also not take the rest of the batch down with it.
    """
    import json as _json

    try:
        return main()
    except llm.QuotaExhausted as e:
        print(f"\nSTOPPED: {e}")
        print("  Every table already read is saved. The same command after the")
        print("  reset carries on from there. Do not add --force.")
        return 2
    except llm.LLMError as e:
        print(f"\nSTOPPED: {e}")
        print("  Tables read before this point are saved; re-run to continue.")
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Tables already read are saved; re-run to continue.")
        return 130
    except _json.JSONDecodeError as e:
        print(f"\nSTOPPED: a saved file is not valid JSON — {e}")
        print("  Usually a model reply cut off while being written. Delete that")
        print("  file from experiments/<doi>/ and run the same command again.")
        return 1
    except Exception as e:                                    # noqa: BLE001
        print(f"\nSTOPPED: {type(e).__name__}: {e}")
        print("\n  This is a fault in the software, not in your paper or your setup.")
        print("  Everything extracted before this point is saved in experiments/<doi>/,")
        print("  so re-running will not repeat the model work.")
        print("\n  Worth sending on: the line above, and the last paper it printed.")
        if os.environ.get("PIPELINE_TRACEBACK"):
            raise
        print("  For the full detail: PIPELINE_TRACEBACK=1 <the same command>")
        return 1


if __name__ == "__main__":
    raise SystemExit(run_reporting_failures())
