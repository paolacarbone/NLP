"""Actually run the pipeline, end to end, with no model.

This file exists because of a specific failure. `run.py` used `pdf_tables` without
importing it. Nothing caught it: every other test imports a module and calls a
function, and none of them executed the script's own flow. So it survived until it
crashed on someone else's machine — at stage 4, after twenty minutes of model
work, with no developer present.

The expensive stages write their output to `experiments/<doi>/` and are skipped
when that output already exists. That is what makes this possible: give the run a
directory that already contains `paper.txt`, `text_records.json` and
`table_records.json`, and stages 1 to 3 are skipped, while stages 4, 5 and 6 —
merge, judge, validate, load — run for real against a temporary database.

Which is exactly where the crash was.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

PDFS = ROOT / "corpus" / "test_pdfs"
GOBETTI = PDFS / ("Application of short-term methods to estimate the environmental "
                  "stress cracking resistance of recycled HDPE.pdf")

pytestmark = pytest.mark.skipif(not GOBETTI.exists(), reason="corpus PDF not present")


def record(sample, prop, value, location="", found_by="text"):
    return {"sample_id": sample, "property": prop, "property_as_written": prop,
            "value": value, "unit": "MPa", "condition": "80 °C", "method": "",
            "location": location, "evidence": location, "found_by": found_by}


@pytest.fixture
def prepared(tmp_path):
    """An output directory that looks like stages 1-3 have already finished."""
    import fitz
    out = tmp_path / "run"
    out.mkdir()
    with fitz.open(GOBETTI) as doc:
        (out / "paper.txt").write_text(
            "\n".join(p.get_text("text") for p in doc), encoding="utf-8")

    (out / "text_records.json").write_text(json.dumps({
        "paper": {"doi": "10.1007/s10965-020-02332-w"},
        "source": "text",
        "samples": [{"sample_name": "R-HDPE 8", "description": ""}],
        "properties": [],
        "records": [record("R-HDPE 8", "strain hardening modulus", "16,9 ± 0,4"),
                    record("R-HDPE 8", "natural draw ratio", "5,5 ± 0,1")],
    }), encoding="utf-8")

    (out / "table_records.json").write_text(json.dumps({
        "paper": {"doi": "10.1007/s10965-020-02332-w"},
        "source": "tables",
        "tables": 3,
        "records": [record("HDPE 1", "< Gp > 80 °C", "12,4 ± 0,8",
                           "Table 3, row HDPE 1, column < Gp > 80 °C", "tables")],
    }), encoding="utf-8")
    return out


@pytest.fixture
def no_model(monkeypatch, tmp_path):
    """No language model, and a throwaway database."""
    import llm
    from backend import store
    monkeypatch.setattr(llm, "check_config", lambda: [])
    monkeypatch.setattr(store.settings, "db_path", str(tmp_path / "test.db"))
    store.reset_connection()
    yield
    store.reset_connection()


def run_pipeline(out_dir, monkeypatch, extra=()):
    """Runs what `python pipeline/run.py` actually runs.

    Deliberately `run_reporting_failures()` rather than `main()`. That wrapper is
    what turns a fault into an explanation of what survived and what to do next,
    and testing `main()` would leave the part a non-developer depends on
    unexercised — which is how the missing import got out in the first place.
    """
    import run
    argv = ["run.py", str(GOBETTI), "--doi", "10.1007/s10965-020-02332-w",
            "--out-dir", str(out_dir), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    return run.run_reporting_failures()


class TestItRunsAtAll:
    """The crash was a NameError on a module that was never imported. Executing the
    flow is the only thing that finds that class of fault."""

    def test_the_whole_pipeline_completes(self, prepared, no_model, monkeypatch):
        assert run_pipeline(prepared, monkeypatch) == 0

    def test_it_writes_the_files_the_next_stage_expects(self, prepared, no_model, monkeypatch):
        run_pipeline(prepared, monkeypatch)
        for name in ("merged.json", "validated.json"):
            assert (prepared / name).exists(), f"{name} was not written"

    def test_every_record_carries_a_verdict_and_a_reason(self, prepared, no_model, monkeypatch):
        """A record with no verdict reaches the review queue with nothing to show
        the reviewer, which is worse than not being there."""
        run_pipeline(prepared, monkeypatch)
        records = json.loads((prepared / "validated.json").read_text())["records"]
        assert records
        for r in records:
            assert r.get("trust") in {"accept", "review"}, r
            assert r.get("trust_reason"), r

    def test_a_table_record_is_checked_against_its_cell(self, prepared, no_model, monkeypatch):
        run_pipeline(prepared, monkeypatch)
        records = json.loads((prepared / "validated.json").read_text())["records"]
        table = [r for r in records if "tables" in str(r.get("found_by"))]
        assert table and any(r.get("cell_check") for r in table)

    def test_a_prose_record_is_checked_against_the_paper(self, prepared, no_model, monkeypatch):
        run_pipeline(prepared, monkeypatch)
        records = json.loads((prepared / "validated.json").read_text())["records"]
        prose = [r for r in records if "tables" not in str(r.get("found_by"))]
        assert prose and any(r.get("prose_check") for r in prose)


class TestItSurvivesAwkwardInput:
    """A run that ends in a traceback is a run someone has to bring a developer to.
    None of these should crash."""

    def test_a_paper_with_no_tables(self, prepared, no_model, monkeypatch):
        json.loads((prepared / "table_records.json").read_text())
        (prepared / "table_records.json").write_text(json.dumps(
            {"paper": {"doi": "x"}, "source": "tables", "records": []}), encoding="utf-8")
        assert run_pipeline(prepared, monkeypatch) == 0

    def test_no_records_at_all(self, prepared, no_model, monkeypatch):
        for name in ("text_records.json", "table_records.json"):
            blob = json.loads((prepared / name).read_text())
            blob["records"] = []
            blob["samples"] = []
            (prepared / name).write_text(json.dumps(blob), encoding="utf-8")
        assert run_pipeline(prepared, monkeypatch) == 0

    def test_a_record_with_no_sample(self, prepared, no_model, monkeypatch):
        blob = json.loads((prepared / "text_records.json").read_text())
        blob["records"].append(record("", "density", "0,96"))
        (prepared / "text_records.json").write_text(json.dumps(blob), encoding="utf-8")
        assert run_pipeline(prepared, monkeypatch) == 0

    def test_a_record_with_no_value(self, prepared, no_model, monkeypatch):
        blob = json.loads((prepared / "text_records.json").read_text())
        blob["records"].append(record("R-HDPE 8", "density", ""))
        (prepared / "text_records.json").write_text(json.dumps(blob), encoding="utf-8")
        assert run_pipeline(prepared, monkeypatch) == 0

    def test_a_location_naming_a_table_that_does_not_exist(self, prepared, no_model, monkeypatch):
        blob = json.loads((prepared / "table_records.json").read_text())
        blob["records"].append(record("HDPE 1", "density", "0,96",
                                      "Table 99, row Z, column Q", "tables"))
        (prepared / "table_records.json").write_text(json.dumps(blob), encoding="utf-8")
        assert run_pipeline(prepared, monkeypatch) == 0

    def test_a_value_that_is_not_a_number(self, prepared, no_model, monkeypatch):
        blob = json.loads((prepared / "text_records.json").read_text())
        blob["records"].append(record("R-HDPE 8", "appearance", "not reported"))
        (prepared / "text_records.json").write_text(json.dumps(blob), encoding="utf-8")
        assert run_pipeline(prepared, monkeypatch) == 0

    def test_a_truncated_records_file(self, prepared, no_model, monkeypatch):
        """A cut-off model reply can leave malformed JSON on disk. The run should
        say so rather than raise."""
        (prepared / "table_records.json").write_text('{"records": [', encoding="utf-8")
        assert run_pipeline(prepared, monkeypatch) != 0
