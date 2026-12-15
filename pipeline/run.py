"""The whole pipeline for one paper: PDF in, checked records out.

    python pipeline/run.py corpus/test_pdfs/paper.pdf --doi 10.1007/x

Stages, in order:

    1  convert the PDF to text
    2  extract materials and measurements from the running text
    3  extract measurements from each table
    4  merge the two and remove duplicates
    5  check every record against the paper
    6  (optional) load the result into the spreadsheet

Every stage writes its output to experiments/<doi>/ and is skipped if that file
already exists. This matters more than it sounds: the model calls are the slow and
costly part, so a failure at the checking stage must never mean paying for the
extraction again. Use --force to redo a stage deliberately.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import combine as combine_stage  # noqa: E402
import extract_tables  # noqa: E402
import extract_text  # noqa: E402
import llm  # noqa: E402
import check_tables  # noqa: E402
import property_aliases  # noqa: E402
import roster  # noqa: E402
import trust  # noqa: E402
import verify_prose  # noqa: E402
import validate as validate_stage  # noqa: E402
from backend import pdf_tables  # noqa: E402


def safe_name(doi: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", doi).strip("_") or "unknown"


def pdf_to_text(pdf: Path) -> str:
    import fitz
    with fitz.open(pdf) as doc:
        return "\n".join(page.get_text("text") for page in doc)


def step(number: int, total: int, title: str) -> None:
    print(f"\n[{number}/{total}] {title}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the whole pipeline on one paper.")
    parser.add_argument("pdf")
    parser.add_argument("--doi", default="", help="DOI; taken from the filename if omitted")
    parser.add_argument("--out-dir", default=None, help="defaults to experiments/<doi>/")
    parser.add_argument("--force", action="store_true", help="redo stages already done")
    parser.add_argument("--skip-tables", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="also run the model-based material/condition check")
    parser.add_argument("--load", action="store_true",
                        help="load the result into the spreadsheet when finished")
    parser.add_argument("--strict", action="store_true",
                        help="keep only measurements found independently by BOTH the "
                             "text pass and the table pass. Fewer rows, and on the "
                             "reference paper every one of them was correct. Use this "
                             "when a wrong row costs more than a missing one.")
    parser.add_argument("--chunk-chars", type=int, default=0)
    parser.add_argument("--max-chunks", type=int, default=0,
                        help="read only the first N chunks — for testing the pipeline "
                             "quickly, not for a real extraction")
    parser.add_argument("--max-tables", type=int, default=0,
                        help="read only the first N tables")
    args = parser.parse_args()

    pdf = Path(args.pdf)
    if not pdf.exists():
        print(f"ERROR: no such file: {pdf}")
        return 1

    problems = llm.check_config()
    if problems:
        print("Cannot run:")
        for p in problems:
            print(f"  - {p}")
        return 1

    doi = args.doi or pdf.stem
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "experiments" / safe_name(doi)
    out_dir.mkdir(parents=True, exist_ok=True)

    text_file = out_dir / "paper.txt"
    work_dir = out_dir / "partial"
    text_json = out_dir / "text_records.json"
    table_json = out_dir / "table_records.json"
    merged_json = out_dir / "merged.json"
    final_json = out_dir / "validated.json"

    total = 5 + (1 if args.load else 0)
    started = time.monotonic()
    where = "on this machine" if llm.is_local() else "via a hosted API"
    print(f"Paper   : {pdf.name}")
    print(f"DOI     : {doi}")
    print(f"Model   : {llm.settings.model_text} ({where})")
    print(f"Output  : {out_dir}")

    # 1 --------------------------------------------------------------- text
    step(1, total, "Converting the PDF to text")
    if text_file.exists() and not args.force:
        print("    already done, reusing")
    else:
        text_file.write_text(pdf_to_text(pdf), encoding="utf-8")
    source = text_file.read_text(encoding="utf-8")
    print(f"    {len(source):,} characters")

    # 2 --------------------------------------------------------- text pass
    step(2, total, "Reading the running text")
    if text_json.exists() and not args.force:
        print("    already done, reusing")
    else:
        if args.force:
            # --force means "pay for it again"; leaving the per-chunk replies in
            # place would make it a no-op and quietly ignore the flag.
            shutil.rmtree(work_dir, ignore_errors=True)
        result = extract_text.extract(source, doi=doi,
                                      chunk_chars=args.chunk_chars or None,
                                      max_chunks=args.max_chunks,
                                      work_dir=work_dir)
        text_json.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        # The stage finished, so the per-chunk replies have served their purpose.
        shutil.rmtree(work_dir, ignore_errors=True)
    text_payload = json.loads(text_json.read_text(encoding="utf-8"))
    from_prose = [s.get("sample_name", "") for s in text_payload.get("samples", [])
                  if s.get("sample_name")]

    # Prefer the roster the paper prints over the one the model inferred. Reading
    # the prose for material names produced 42 materials for a paper describing
    # eleven — "R-HDPE 15, 20 … 100" out of phrases like "25% R-HDPE", and
    # "R-HDPE 8-6" off a figure label. Six of the ten papers print the list
    # outright, in a recipe table, a materials key or a results-table header.
    printed = roster.from_tables(pdf)
    combined = roster.merge(printed, from_prose,
                            text_file.read_text(encoding="utf-8") if text_file.exists() else "")
    names = combined["names"]
    if combined.get("invented"):
        print(f"    {len(combined['invented'])} name(s) from the text appear nowhere in "
              f"the paper, dropped: {', '.join(combined['invented'][:6])}")
    if printed["names"]:
        print(f"    roster from {', '.join(printed['sources'])}: "
              f"{len(printed['names'])} material(s)")
        if combined["from_prose_only"]:
            print(f"    {len(combined['from_prose_only'])} more named only in the text "
                  f"— kept, unverified: {', '.join(combined['from_prose_only'][:6])}")
    else:
        print("    no roster printed in any table — material names come from the "
              "text alone and cannot be checked against one")

    alias_map = property_aliases.build_paper_map(text_payload.get("properties", []))
    print(f"    {len(names)} material(s), {len(text_payload.get('records', []))} measurement(s)")

    # 3 -------------------------------------------------------- table pass
    step(3, total, "Reading the tables")
    if args.skip_tables:
        print("    skipped")
        table_payload = {"records": [], "source": "tables"}
    elif table_json.exists() and not args.force:
        print("    already done, reusing")
        table_payload = json.loads(table_json.read_text(encoding="utf-8"))
    else:
        table_payload = extract_tables.extract(pdf, doi=doi, sample_names=names,
                                               paper_alias_map=alias_map,
                                               max_tables=args.max_tables)
        table_json.write_text(json.dumps(table_payload, indent=2, ensure_ascii=False),
                              encoding="utf-8")

    # 4 ----------------------------------------------------------- combine
    step(4, total, "Merging the two passes and removing duplicates")
    merged = combine_stage.combine([text_payload, table_payload])
    merged_json.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    s = merged["combine_summary"]
    print(f"    {s['records_in']} -> {s['records_out']} record(s), "
          f"{s['duplicates_removed']} duplicate(s) removed, "
          f"{s['confirmed_by_both_passes']} found by both passes")

    # 4b ------------------------------------------------- judge every record
    # Each record is checked against the paper that produced it, by whichever
    # means its source allows:
    #
    #   from a table  the record cites a cell, and the rebuilt grid IS that
    #                 table, so the value is looked up (check_tables.verify)
    #   from prose    there is no cell, so instead: does the paper print this
    #                 number beside this material, and name this property in the
    #                 same breath? (verify_prose.check)
    #
    # Prose records used to be unverifiable and were therefore all flagged, which
    # made the text pass look worthless when it was merely unchecked. On four
    # papers it produces 152 records the paper demonstrably supports.
    paper_text = source
    grids = check_tables.grids_for(pdf)
    kinds = {str(r.number): trust.classify_table(r.caption)
             for r in pdf_tables.find_tables(pdf)}
    known = trust.check_names([r.get("sample_id") for r in merged["records"]], paper_text)

    kept, rejected = [], 0
    tally: dict[str, int] = {}
    for record in merged["records"]:
        verdict, why = trust.decide(record, known, kinds)
        if verdict == trust.REJECT:
            rejected += 1
            continue

        if "tables" in str(record.get("found_by") or ""):
            outcome, detail = check_tables.verify(record, grids)
            record["cell_check"] = outcome
            if outcome == check_tables.DISAGREES:
                verdict, why = trust.REVIEW, detail
            elif outcome == check_tables.UNRESOLVED and verdict == trust.ACCEPT:
                verdict, why = trust.REVIEW, f"not checked against the table — {detail}"
            tally[f"table:{outcome}"] = tally.get(f"table:{outcome}", 0) + 1
        else:
            outcome, detail = verify_prose.check(record, paper_text)
            record["prose_check"] = outcome
            if outcome == verify_prose.CONFIRMED:
                verdict, why = trust.ACCEPT, ("the paper states this value for this "
                                              "material, naming the property")
            else:
                verdict, why = trust.REVIEW, detail or why
            tally[f"prose:{outcome}"] = tally.get(f"prose:{outcome}", 0) + 1

        record["trust"], record["trust_reason"] = verdict, why
        kept.append(record)

    merged["records"] = kept
    accepted = sum(1 for r in kept if r["trust"] == trust.ACCEPT)
    print(f"    {len(kept)} kept, {rejected} rejected — material named nowhere in the paper")
    print(f"    {accepted} confirmed against the paper, {len(kept) - accepted} flagged")
    for key in sorted(tally):
        print(f"      {tally[key]:>4}  {key}")

    # 5 ----------------------------------------------------------- validate
    step(5, total, "Checking the records against the paper")
    validated = validate_stage.validate(merged, source, with_model=args.verify)
    final_json.write_text(json.dumps(validated, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6 --------------------------------------------------------------- load
    if args.load:
        step(6, total, "Loading into the spreadsheet")
        command = [sys.executable, str(ROOT / "app" / "scripts" / "load_from_pipeline.py"),
                   str(final_json), "--doi", doi, "--pdf", str(pdf.resolve()), "--replace"]
        outcome = subprocess.run(command, cwd=ROOT / "app")
        if outcome.returncode != 0:
            print("    loading failed — the results are still on disk")

    v = validated["validation"]
    print(f"\nDone in {time.monotonic() - started:.0f}s")
    print(f"  {v['records']} record(s): {v['flagged_for_review']} need a look, "
          f"{v['records'] - v['flagged_for_review']} passed every check")
    print(f"  {v['possible_misses']} number(s) in the paper that no record covers")
    print(f"  results: {final_json}")
    if not args.load:
        print(f"\n  to put this in the spreadsheet:\n"
              f"    cd app && python scripts/load_from_pipeline.py "
              f"\"{final_json}\" --doi {doi} --replace")
    return 0


def run_reporting_failures() -> int:
    """main(), but a model failure prints advice instead of a stack trace.

    A traceback is the wrong output for "the account ran out of tokens": it looks
    like the software broke, and it buries the one thing worth knowing — that the
    work so far is saved and the same command will pick it up.
    """
    try:
        return main()
    except llm.QuotaExhausted as e:
        print(f"\nSTOPPED: {e}")
        print("  Every chunk already read is saved. Running the SAME command after")
        print("  the reset carries on from there — it does not start again, and")
        print("  does not pay for those chunks twice.")
        print("  Do not add --force: that deliberately throws the saved work away.")
        return 2
    except llm.LLMError as e:
        print(f"\nSTOPPED: {e}")
        print("  Work completed before this point is saved; re-run to continue.")
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Chunks already read are saved; re-run to continue.")
        return 130
    except json.JSONDecodeError as e:
        print(f"\nSTOPPED: a saved file is not valid JSON — {e}")
        print("  This usually means a model reply was cut off while being written.")
        print("  Delete that file from experiments/<doi>/ and run the same command")
        print("  again; only the stage that produced it will be redone.")
        return 1
    except Exception as e:                                    # noqa: BLE001
        # Anything not anticipated. The person running this is not the person who
        # wrote it, and a stack trace tells them nothing they can act on — while
        # hiding the one fact that matters, which is that the expensive work is
        # already on disk. So: say what broke, say what survived, and say what to
        # do. Still returns non-zero, so a script calling this knows it failed.
        print(f"\nSTOPPED: {type(e).__name__}: {e}")
        print("\n  This is a fault in the software, not in your paper or your setup.")
        print("  Everything extracted before this point is saved in experiments/<doi>/,")
        print("  so re-running the same command will not repeat the model work.")
        print("\n  Worth sending on: the line above, and the last stage that printed.")
        if os.environ.get("PIPELINE_TRACEBACK"):
            raise
        print("  For the full detail: PIPELINE_TRACEBACK=1 <the same command>")
        return 1


if __name__ == "__main__":
    raise SystemExit(run_reporting_failures())
