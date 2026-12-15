"""One stage must not delete another stage's work.

`run_tables.py --load` re-validates what is already on disk and writes merged.json.
run.py writes the same file with prose records in it too, so the cheap table-only
stage was able to overwrite records it had no way to produce.

Not hypothetical. The RSC paper (c5ra21115h) has no tables at all; both its records
came from the text pass. Running `--load` across the corpus replaced them with the
empty table result and the paper went from 2 records to 0, silently, with "0 kept"
printed as though that were the finding.

These tests drive the real `run_tables.finish()`. An earlier version of this file
asserted against a copy of the carry-over logic pasted into the test, which would
have passed with run_tables.py deleted — a test of the test.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import run_tables  # noqa: E402


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """Everything finish() needs except the part under test.

    The PDF, the grids, the trust rules and the database are all stubbed; what
    stays real is the merge, the carry-over and the write.
    """
    import check_tables
    import trust
    import validate as validate_stage

    (tmp_path / "paper.txt").write_text("R-HDPE 1 had a density of 0.96 g/cm3.",
                                        encoding="utf-8")
    monkeypatch.setattr(run_tables.pdf_tables, "find_tables", lambda pdf: [])
    monkeypatch.setattr(run_tables.roster, "from_tables",
                        lambda pdf: {"names": [], "where": {}, "sources": []})
    monkeypatch.setattr(check_tables, "grids_for", lambda pdf: {})
    monkeypatch.setattr(check_tables, "verify",
                        lambda *a, **k: (check_tables.AGREES, "stubbed"))
    # Every sample name counts as found, so the keep-rule does not remove
    # records for a reason unrelated to what these tests are about.
    monkeypatch.setattr(trust, "check_names",
                        lambda names, source: {str(n): True for n in names})
    monkeypatch.setattr(trust, "decide", lambda r, names, kinds: (trust.ACCEPT, "ok"))
    monkeypatch.setattr(validate_stage, "validate",
                        lambda merged, source, **k: merged)
    # finish() imports subprocess inside the function, so patch the module itself.
    import subprocess
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: type("R", (), {"returncode": 0})())
    return {"pdf": tmp_path / "paper.pdf", "doi": "10.0/test"}


def records_after(stub, tmp_path, previous, payloads, capsys):
    if previous is not None:
        (tmp_path / "merged.json").write_text(json.dumps({"records": previous}),
                                              encoding="utf-8")
    run_tables.finish(stub, tmp_path, *payloads)
    capsys.readouterr()
    written = json.loads((tmp_path / "merged.json").read_text(encoding="utf-8"))
    return written["records"]


def table_record(sample="R-HDPE 1", value="0.96"):
    return {"source": "tables", "sample_id": sample, "property": "density",
            "value": value, "location": "Table 1, row R-HDPE 1, column Density"}


def prose_record(sample="R-HDPE 1", value="0.96"):
    return {"source": "text", "sample_id": sample, "property": "density",
            "value": value, "evidence": "R-HDPE 1 had a density of 0.96 g/cm3."}


def test_prose_records_survive_a_table_only_load(stub, tmp_path, capsys):
    """The RSC case: no tables, prose records already on disk, nothing to replace
    them with."""
    before = [prose_record(value="200"), prose_record(value="375")]
    after = records_after(stub, tmp_path, before, [{"records": []}], capsys)
    assert len(after) == 2, "a table pass with no tables deleted the text pass's work"
    assert all(r["source"] == "text" for r in after)


def test_table_records_are_replaced_not_appended(stub, tmp_path, capsys):
    """Refreshing must not double up the records this stage does own."""
    before = [table_record(value="1"), table_record("R-HDPE 2", "2")]
    fresh = [table_record(value="1.0"), table_record("R-HDPE 2", "2"),
             table_record("R-HDPE 3", "3")]
    after = records_after(stub, tmp_path, before, [{"records": fresh}], capsys)
    assert len(after) == 3
    assert {r["value"] for r in after} == {"1.0", "2", "3"}


def test_a_pass_that_runs_supersedes_its_own_earlier_output(stub, tmp_path, capsys):
    """Once --load reads text_records.json directly, the old prose records on disk
    are a superseded copy, not extra evidence.

    Carrying over by source alone re-added them on top of the freshly evaluated
    ones, and on the RSC paper the two it kept were prompt-leakage artefacts
    ("free volume > 0") from a build whose bugs had since been fixed.
    """
    before = [prose_record(value="> 0")]
    fresh_prose = [prose_record(value="0.96")]
    after = records_after(stub, tmp_path, before, [{"records": fresh_prose}], capsys)
    assert len(after) == 1, "a superseded copy of the prose records was carried over"
    assert after[0]["value"] == "0.96"


def test_both_kinds_present_keeps_prose_and_refreshes_tables(stub, tmp_path, capsys):
    before = [table_record(value="1"), prose_record(value="9")]
    after = records_after(stub, tmp_path, before,
                          [{"records": [table_record(value="1.5")]}], capsys)
    by_source = {r["source"]: r["value"] for r in after}
    assert by_source == {"tables": "1.5", "text": "9"}


def test_a_corrupt_merged_file_costs_the_carry_over_not_the_run(stub, tmp_path, capsys):
    """Wrong in the safe direction: the fresh records are still written."""
    (tmp_path / "merged.json").write_text("{not json", encoding="utf-8")
    run_tables.finish(stub, tmp_path, {"records": [table_record()]})
    capsys.readouterr()
    written = json.loads((tmp_path / "merged.json").read_text(encoding="utf-8"))
    assert len(written["records"]) == 1


def test_records_with_no_source_are_not_carried_over(stub, tmp_path, capsys):
    """A record that cannot say where it came from is not evidence to preserve."""
    before = [{"sample_id": "R-HDPE 1", "value": "1", "property": "density"}]
    after = records_after(stub, tmp_path, before, [{"records": []}], capsys)
    assert after == []


def test_both_record_files_are_loaded_when_both_exist(tmp_path):
    """--load reads text_records.json as well, not only the table file.

    1,456 prose records sat in text_records.json across five papers, extracted and
    paid for, because this stage only ever opened the table file.
    """
    source = (ROOT / "pipeline" / "run_tables.py").read_text(encoding="utf-8")
    load_block = source.split("if args.load and not args.force:")[1][:1500]
    assert "text_records.json" in load_block, \
        "--load no longer reads the text pass's output"
