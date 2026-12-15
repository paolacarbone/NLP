"""Failures that reach the person running this, not the person who wrote it.

Each test here corresponds to something that actually went wrong when the pipeline
was pointed at inputs and conditions outside the corpus it was built on.
"""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import safely  # noqa: E402


# --- A PDF that will not open ----------------------------------------------
#
# The generic handler says "This is a fault in the software, not in your paper or
# your setup." For a truncated download that is not merely unhelpful, it is false,
# and it points the reader away from the one thing they can fix.

class EmptyFileError(Exception):
    """Named as PyMuPDF names it; safely.py matches on the name, not the class."""


class FileDataError(Exception):
    pass


@pytest.mark.parametrize("error", [EmptyFileError, FileDataError])
def test_an_unopenable_pdf_is_blamed_on_the_file(capsys, error):
    def main():
        raise error("Failed to open file 'paper.pdf' as type pdf.")

    assert safely.run(main) == 1
    out = capsys.readouterr().out
    assert "problem with the file" in out
    assert "not a fault in the software" not in out
    assert "fault in the software, not in your paper" not in out, \
        "told the reader their paper was fine when the paper is the problem"
    assert "download it" in out          # the message wraps across a line here


def test_an_ordinary_bug_is_still_blamed_on_the_software(capsys):
    """The specific case above must not swallow the general one."""
    def main():
        raise NameError("name 'pdf_tables' is not defined")

    assert safely.run(main) == 1
    out = capsys.readouterr().out
    assert "fault in the software" in out
    assert "NameError" in out


def test_an_interrupt_says_the_work_is_saved(capsys):
    def main():
        raise KeyboardInterrupt

    assert safely.run(main) == 130
    assert "saved" in capsys.readouterr().out


# --- One database, wherever you run from ------------------------------------
#
# db_path() returned a relative path, so the loader (cwd=app/) and doctor.py
# (cwd=project root) used different files. doctor reported "database writable —
# 0 paper(s)" against an empty file it had just created, immediately after a load
# of ten papers had succeeded into the real one.

def test_the_database_path_does_not_depend_on_the_working_directory(monkeypatch):
    from backend import store

    first = store.db_path()
    monkeypatch.chdir(ROOT / "pipeline")
    assert store.db_path() == first
    monkeypatch.chdir(ROOT)
    assert store.db_path() == first
    assert first.is_absolute()


def test_an_absolute_configured_path_is_honoured(monkeypatch, tmp_path):
    """Tests and anyone with a real deployment pass an absolute path; keep it."""
    from backend import store

    wanted = tmp_path / "somewhere" / "else.db"
    monkeypatch.setattr(store.settings, "db_path", str(wanted), raising=False)
    assert store.db_path() == wanted


# --- A bad file in a folder of good ones ------------------------------------
#
# plan() surveys every PDF before any model call. One unreadable file used to end
# the batch before it started, which for a folder of twenty papers with one bad
# download in it means nineteen papers do not run.

def test_a_batch_survives_an_unreadable_pdf(tmp_path, capsys, monkeypatch):
    import run_tables

    (tmp_path / "broken.pdf").write_bytes(b"")
    (tmp_path / "alsobroken.pdf").write_bytes(b"%PDF-1.4 not really")

    def fake_find_tables(pdf):
        if "good" in pdf.name:
            return []
        raise FileDataError(f"Failed to open file '{pdf}' as type pdf.")

    (tmp_path / "good.pdf").write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(run_tables.pdf_tables, "find_tables", fake_find_tables)
    monkeypatch.setattr(run_tables.roster, "from_tables",
                        lambda pdf: {"names": [], "sources": []})

    items = run_tables.plan(tmp_path, only=None, skip=None)

    assert len(items) == 1, "the readable paper was dropped along with the bad ones"
    assert items[0]["pdf"].name == "good.pdf"
    out = capsys.readouterr().out
    assert out.count("SKIPPED") == 2
    assert "downloading it again" in out


# --- The preflight check must notice new code ------------------------------
#
# doctor.py listed the modules it imported by hand. Four added later were never
# checked — including safely.py, which every command depends on, and the two
# commands the documentation tells people to run — while the report still read
# "all 17 pipeline modules import" and sounded complete.

def test_doctor_checks_every_pipeline_module():
    import doctor

    on_disk = {p.stem for p in (ROOT / "pipeline").glob("*.py")
               if not p.stem.startswith("_")}

    seen = []

    class Recorder:
        def add(self, level, message, detail=""):
            seen.append(message)

    doctor.check_imports(Recorder())
    assert seen, "check_imports reported nothing"
    assert str(len(on_disk)) in seen[0], (
        f"doctor reported {seen[0]!r} but there are {len(on_disk)} modules — "
        "the module list has fallen behind the directory again")


def test_doctor_import_check_is_not_a_hardcoded_list():
    """Guards the mechanism, not just today's count."""
    source = (ROOT / "pipeline" / "doctor.py").read_text(encoding="utf-8")
    body = source.split("def check_imports")[1].split("\ndef ")[0]
    assert ".glob(" in body, "check_imports no longer discovers modules from disk"
