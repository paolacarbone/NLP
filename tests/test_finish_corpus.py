"""The overnight run has to be worth reading in the morning.

finish_corpus.py is what a person runs and leaves. The failure it must not have is
the one that wastes a night: stopping at paper three of thirteen because paper
three had a problem, and being discovered at 8am with ten papers still untouched.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import finish_corpus  # noqa: E402


@pytest.fixture
def folder(tmp_path):
    for name in ("a", "b", "c", "d"):
        (tmp_path / f"{name}.pdf").write_bytes(b"%PDF-1.4")
    return tmp_path


def drive(monkeypatch, folder, outcomes, argv=("--go",)):
    """Run main() over a folder, with run_one answering from `outcomes`."""
    attempted = []

    def fake_run_one(pdf, doi, force):
        attempted.append(pdf.stem)
        return outcomes.get(pdf.stem, (True, ""))

    monkeypatch.setattr(finish_corpus, "preflight", lambda: True)
    monkeypatch.setattr(finish_corpus, "run_one", fake_run_one)
    monkeypatch.setattr(sys, "argv",
                        ["finish_corpus.py", "--folder", str(folder), *argv])
    code = finish_corpus.main()
    return attempted, code


def test_one_failure_does_not_stop_the_rest(monkeypatch, folder, capsys):
    attempted, code = drive(monkeypatch, folder, {"b": (False, "exited with status 1")})
    assert attempted == ["a", "b", "c", "d"], "the batch stopped at the failure"
    assert code == 0, "one bad paper out of four should not report total failure"
    out = capsys.readouterr().out
    assert "3 of 4 paper(s) ran" in out
    assert "1 did not" in out and "b —" in out


def test_every_failure_reports_non_zero(monkeypatch, folder):
    outcomes = {n: (False, "exited with status 1") for n in "abcd"}
    attempted, code = drive(monkeypatch, folder, outcomes)
    assert attempted == ["a", "b", "c", "d"]
    assert code == 1, "a run where nothing worked must not look like success"


def test_a_raising_run_is_caught_not_propagated(monkeypatch, folder):
    """run_one promises never to raise; hold it to that."""
    def explode(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(finish_corpus, "preflight", lambda: True)
    monkeypatch.setattr(finish_corpus.subprocess, "run", explode)
    ok, why = finish_corpus.run_one(folder / "a.pdf", "10.0/x", force=False)
    assert ok is False
    assert "OSError" in why


def test_nothing_runs_when_the_preflight_fails(monkeypatch, folder):
    attempted = []
    monkeypatch.setattr(finish_corpus, "preflight", lambda: False)
    monkeypatch.setattr(finish_corpus, "run_one",
                        lambda *a, **k: attempted.append(a) or (True, ""))
    monkeypatch.setattr(sys, "argv",
                        ["finish_corpus.py", "--folder", str(folder), "--go"])
    assert finish_corpus.main() == 1
    assert attempted == [], "model work started despite a failed preflight"


def test_a_dry_run_touches_nothing(monkeypatch, folder, capsys):
    attempted, code = drive(monkeypatch, folder, {}, argv=())
    assert attempted == []
    assert code == 0
    assert "dry run" in capsys.readouterr().out


def test_a_missing_folder_is_a_message_not_a_traceback(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv",
                        ["finish_corpus.py", "--folder", str(tmp_path / "gone"), "--go"])
    assert finish_corpus.main() == 1
    assert "no such folder" in capsys.readouterr().out


def test_only_filters_without_dropping_the_rest_of_the_argument_handling(
        monkeypatch, folder):
    attempted, code = drive(monkeypatch, folder, {}, argv=("--go", "--only", "c"))
    assert attempted == ["c"]
