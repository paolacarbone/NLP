"""Run every paper all the way through, in one command, and survive the night.

    python pipeline/finish_corpus.py            # what it would do
    python pipeline/finish_corpus.py --go       # actually do it

The table pass has been run across the corpus; the text pass has not, so no paper
currently has a prose record in it. This is what closes that gap. It is the only
outstanding work on the project, and it is model time rather than development.

Three things it does that running the commands by hand does not:

  * checks first. doctor.py runs before any model call, so a stopped model server
    or an unreadable PDF is a message in ten seconds rather than a failure two
    hours in.
  * carries on. One paper failing does not stop the other twelve. Failures are
    collected and printed together at the end, so an overnight run is worth
    reading in the morning even if part of it went wrong.
  * resumes. Stages already finished are on disk and are not paid for twice.
    Interrupt it, re-run the same command, and it picks up.

Expect tens of minutes per paper on a laptop, so start it and leave it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import safely  # noqa: E402


def papers(folder: Path) -> list[tuple[Path, str]]:
    dois = {}
    doi_file = ROOT / "corpus" / "dois.json"
    if doi_file.exists():
        dois = {k: v for k, v in json.loads(doi_file.read_text(encoding="utf-8")).items()
                if not k.startswith("_") and isinstance(v, str)}
    return [(pdf, dois.get(pdf.stem, pdf.stem)) for pdf in sorted(folder.glob("*.pdf"))]


def preflight() -> bool:
    print("=" * 78)
    print("Checking before starting. No model work happens until this passes.")
    print("=" * 78)
    outcome = subprocess.run([sys.executable, str(ROOT / "pipeline" / "doctor.py")])
    if outcome.returncode != 0:
        print("\nNot starting: fix the problems above first. Nothing has been changed.")
        return False
    return True


def run_one(pdf: Path, doi: str, force: bool) -> tuple[bool, str]:
    """One paper, both passes, into the database. Never raises."""
    command = [sys.executable, str(ROOT / "pipeline" / "run.py"), str(pdf),
               "--doi", doi, "--verify", "--load"]
    if force:
        command.append("--force")
    try:
        outcome = subprocess.run(command, cwd=ROOT)
    except Exception as e:                                   # noqa: BLE001
        return False, f"could not be started: {type(e).__name__}: {e}"
    if outcome.returncode != 0:
        return False, f"exited with status {outcome.returncode}"
    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run every paper through both passes and load the results.")
    parser.add_argument("--go", action="store_true",
                        help="actually run; without it, only says what it would do")
    parser.add_argument("--force", action="store_true",
                        help="redo stages already finished")
    parser.add_argument("--folder", default=str(ROOT / "corpus" / "test_pdfs"))
    parser.add_argument("--only", nargs="+", metavar="TEXT",
                        help="only papers whose filename contains one of these")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"STOPPED: no such folder — {folder}")
        return 1

    todo = papers(folder)
    if args.only:
        todo = [(p, d) for p, d in todo
                if any(t.lower() in p.stem.lower() for t in args.only)]
    if not todo:
        print(f"No PDFs to run in {folder}")
        return 1

    print(f"\n{len(todo)} paper(s) in {folder}:")
    for pdf, _ in todo:
        print(f"    {pdf.stem[:70]}")

    if not args.go:
        print("\nThis is a dry run. Add --go to start.")
        print("  Expect tens of minutes per paper. It resumes if interrupted.")
        return 0

    if not preflight():
        return 1

    started = time.time()
    done, failed = [], []
    for index, (pdf, doi) in enumerate(todo, start=1):
        elapsed = time.time() - started
        print("\n" + "=" * 78)
        print(f"[{index}/{len(todo)}] {pdf.stem[:60]}")
        if done:
            each = elapsed / len(done)
            left = each * (len(todo) - index + 1)
            print(f"  {elapsed / 60:.0f} min so far, roughly {left / 60:.0f} min left")
        print("=" * 78)

        ok, why = run_one(pdf, doi, args.force)
        (done if ok else failed).append((pdf.stem[:60], why))

    print("\n" + "=" * 78)
    print(f"Finished in {(time.time() - started) / 60:.0f} minutes. "
          f"{len(done)} of {len(todo)} paper(s) ran.")
    if failed:
        print(f"\n{len(failed)} did not:")
        for name, why in failed:
            print(f"    {name} — {why}")
        print("\n  Their earlier stages are still saved. Running this command again")
        print("  retries only what did not finish.")
    print("\nWhat to look at now:")
    print("    python pipeline/report.py        every paper, recall against the keys")
    print("    python pipeline/export_dataset.py      rebuild the CSV and JSON")
    # A run where nothing worked exits non-zero; a run where most worked does not,
    # because an overnight batch that stops the shell script after it on one bad
    # paper is worse than one that reports the bad paper and carries on.
    return 1 if not done else 0


if __name__ == "__main__":
    safely.guard(main)
