"""Check everything before spending an hour on a run.

    python pipeline/doctor.py

Run this first, and after changing anything. It takes a few seconds, calls no
model, and answers the question "will a real run get all the way through?" — which
is otherwise only answered by starting one and waiting.

It exists because of a specific failure. A missing import in run.py crashed the
pipeline at stage 4, on someone else's machine, after twenty minutes of model
work, with no developer present. Nothing had caught it: the tests imported modules
and called functions, but nothing executed the pipeline's own path.

So the last check here does exactly that — pushes a synthetic record through the
merge, the trust rules, both verification routes and validation. It is the only
one that catches a fault of that kind, and it is the reason to run this at all.

Every check prints what to do about a failure. Exit code 0 means a real run should
complete.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

OK, WARN, FAIL = "ok", "warn", "FAIL"


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, what: str, detail: str = "") -> None:
        self.rows.append((status, what, detail))
        mark = {OK: "  ok  ", WARN: " warn ", FAIL: " FAIL "}[status]
        print(f"[{mark}] {what}")
        if detail:
            for line in detail.splitlines():
                print(f"         {line}")

    @property
    def failed(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == FAIL)

    @property
    def warned(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == WARN)


def check_imports(r: Report) -> None:
    """Every module the pipeline needs, imported the way the pipeline imports it.

    Discovered from the directory rather than listed here. The list was written by
    hand and then fell behind: four modules added later — including the error
    handler every command depends on, and the two commands the documentation tells
    people to run — were never checked, while the report still said "all 17
    modules import" and sounded complete. A check that cannot notice new code is
    worth less than it appears, and this one exists precisely because a missing
    import reached someone else's machine.
    """
    modules = sorted(p.stem for p in Path(__file__).resolve().parent.glob("*.py")
                     if not p.stem.startswith("_"))
    broken = []
    for name in modules:
        try:
            __import__(name)
        except Exception as e:                                # noqa: BLE001
            broken.append(f"{name}: {type(e).__name__}: {e}")
    if broken:
        r.add(FAIL, f"{len(broken)} module(s) will not import", "\n".join(broken))
    else:
        r.add(OK, f"all {len(modules)} pipeline modules import")


def check_settings(r: Report) -> None:
    try:
        from backend.config import settings
    except Exception as e:                                    # noqa: BLE001
        r.add(FAIL, "settings will not load", f"{type(e).__name__}: {e}")
        return

    env = ROOT / "app" / ".env"
    if not env.exists():
        r.add(FAIL, "app/.env is missing",
              "Create it — the contents are in README.md under 'Configure'.")
    else:
        r.add(OK, "app/.env found")

    if not settings.model_text:
        r.add(FAIL, "MODEL_TEXT is not set in app/.env")
    elif settings.model_text == "llama3.1:8b":
        r.add(FAIL, "MODEL_TEXT is the plain model, not the wide-context one",
              "Plain llama3.1:8b has a 4,096-token window. Ollama does not error\n"
              "when a prompt exceeds it — it discards the start of the prompt and\n"
              "keeps going, so answers come back well-formed and wrong.\n"
              "Build the wide one (README, 'Set up the model') and set\n"
              "MODEL_TEXT=llama3.1:8b-ctx")
    else:
        r.add(OK, f"model: {settings.model_text}")


def check_model_server(r: Report) -> None:
    import llm
    problems = llm.check_config()
    if problems:
        r.add(FAIL, "the model is not ready", "\n".join(problems))
    else:
        r.add(OK, "model server responding, context window large enough")


def check_corpus(r: Report) -> None:
    import json
    pdfs = sorted((ROOT / "corpus" / "test_pdfs").glob("*.pdf"))
    if not pdfs:
        r.add(WARN, "no PDFs in corpus/test_pdfs/",
              "Put the papers you want read there.")
        return
    r.add(OK, f"{len(pdfs)} PDF(s) in corpus/test_pdfs/")

    doi_file = ROOT / "corpus" / "dois.json"
    try:
        raw = json.loads(doi_file.read_text(encoding="utf-8"))
    except Exception as e:                                    # noqa: BLE001
        r.add(FAIL, "corpus/dois.json cannot be read", f"{type(e).__name__}: {e}")
        return
    known = {k for k in raw if not k.startswith("_")}
    missing = [p.stem for p in pdfs if p.stem not in known]
    if missing:
        r.add(WARN, f"{len(missing)} PDF(s) have no DOI in corpus/dois.json",
              "They will still run, filed under their filename, without title or\n"
              "authors from Crossref:\n" + "\n".join(f"  {m[:64]}" for m in missing[:5]))
    else:
        r.add(OK, "every PDF has a DOI")


def check_tables_readable(r: Report) -> None:
    """Can the table finder actually read these PDFs?"""
    from backend import pdf_tables
    pdfs = sorted((ROOT / "corpus" / "test_pdfs").glob("*.pdf"))
    if not pdfs:
        return
    broken, without = [], []
    for pdf in pdfs:
        try:
            regions = pdf_tables.find_tables(pdf)
            if not regions:
                without.append(pdf.stem)
            else:
                for region in regions:
                    pdf_tables.grid(pdf, region)
        except Exception as e:                                # noqa: BLE001
            broken.append(f"{pdf.stem[:44]}: {type(e).__name__}: {e}")
    if broken:
        r.add(FAIL, f"{len(broken)} PDF(s) could not be read", "\n".join(broken))
    else:
        r.add(OK, f"all {len(pdfs)} PDF(s) readable")
    if without:
        r.add(WARN, f"{len(without)} paper(s) contain no tables",
              "Not a fault — the table pass will produce nothing for them, and the\n"
              "report shows them as '—' rather than zero:\n"
              + "\n".join(f"  {w[:64]}" for w in without[:5]))


def check_database(r: Report) -> None:
    try:
        from backend import store
        store.connect()
        stats = store.stats()
        r.add(OK, f"database writable — {stats['papers']} paper(s), "
                  f"{stats['records']} record(s)")
    except Exception as e:                                    # noqa: BLE001
        r.add(FAIL, "the database cannot be opened", f"{type(e).__name__}: {e}")


def check_the_whole_path(r: Report) -> None:
    """Push a made-up record through every stage after extraction.

    This is the check that matters. The stages before it are guarded by the model
    server being up; the stages after it are pure code, run only at the end of a
    long job, and are therefore exactly where a fault costs the most. A NameError
    here is free to find and expensive to meet.
    """
    import combine as combine_stage
    import trust
    import validate as validate_stage
    import verify_prose
    import check_tables

    paper = ("R-HDPE 8 was tested. The strain hardening modulus was 16,9 MPa "
             "at 80 C, and the natural draw ratio 5,5.")
    payload = {
        "paper": {"doi": "10.0000/doctor"},
        "source": "text",
        "samples": [{"sample_name": "R-HDPE 8", "description": ""}],
        "properties": [],
        "records": [{
            "sample_id": "R-HDPE 8", "property": "strain hardening modulus",
            "property_as_written": "strain hardening modulus", "value": "16,9",
            "unit": "MPa", "condition": "80 °C", "method": "", "evidence": "",
            "location": "", "found_by": "text",
        }],
    }
    try:
        merged = combine_stage.combine([payload])
        known = trust.check_names(
            [x.get("sample_id") for x in merged["records"]], paper)
        for record in merged["records"]:
            verdict, why = trust.decide(record, known, {})
            verify_prose.check(record, paper)
            check_tables.verify(record, {})
            record["trust"], record["trust_reason"] = verdict, why
        validate_stage.validate(merged, paper, with_model=False)
    except Exception as e:                                    # noqa: BLE001
        r.add(FAIL, "the checking stages crash on a simple record",
              f"{type(e).__name__}: {e}\n"
              "A real run would get this far and then fail, after paying for the\n"
              "extraction. Fix this before running anything.")
        return
    r.add(OK, "merge, trust rules, both verifications and validation all run")


def main() -> int:
    import io
    import contextlib

    print("Checking the system before a run.\n")
    r = Report()
    check_imports(r)
    check_settings(r)
    check_model_server(r)
    check_corpus(r)
    check_tables_readable(r)
    check_database(r)
    # validate() prints its own progress, which is noise here.
    with contextlib.redirect_stdout(io.StringIO()):
        quiet = Report()
        check_the_whole_path(quiet)
    for status, what, detail in quiet.rows:
        r.add(status, what, detail)

    print()
    if r.failed:
        print(f"{r.failed} problem(s) to fix before running. Each is explained above.")
        return 1
    if r.warned:
        print(f"Ready to run. {r.warned} thing(s) worth knowing, noted above.")
        return 0
    print("Ready to run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
