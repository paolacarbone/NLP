"""Write the dataset out of the database, as a file the group can open.

    python pipeline/export_dataset.py

Produces dataset/hdpe_property_records.csv and .json — the deliverable the whole
pipeline exists to make.

It exists because it did not. The dataset files were in the repository and the
README pointed at them, but nothing in the codebase could produce them: they had
been made once by hand and were, from then on, a claim rather than a result. Anyone
cloning the repository and running the pipeline would have got a database and no way
to turn it into the thing being promised.

The columns are the app's export columns, imported rather than restated, so the
file downloaded from the web interface and the file in the repository cannot drift
apart.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import safely  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Write the dataset from the database.")
    parser.add_argument("--out", default=str(ROOT / "dataset"))
    parser.add_argument("--name", default="hdpe_property_records")
    parser.add_argument("--verified-only", action="store_true",
                        help="only rows a person has confirmed")
    parser.add_argument("--per-paper", action="store_true",
                        help="also write one file per paper, into <out>/by_paper/")
    args = parser.parse_args()

    from backend import store
    from backend.routers.export import _rows

    rows, columns = _rows(args.verified_only)
    if not rows:
        print(f"STOPPED: the database has no records — {store.db_path()}")
        print("  Run the pipeline first:  python pipeline/finish_corpus.py --go")
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # One file per paper, for showing a single paper beside its own results. The
    # combined file is the dataset; these are the same rows, split, so that nobody
    # has to filter a 742-row spreadsheet to talk about one paper — and so that
    # splitting it is a command rather than something done by hand each time.
    if args.per_paper:
        by_paper = out / "by_paper"
        by_paper.mkdir(parents=True, exist_ok=True)
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(row["doi"], []).append(row)
        print(f"  one file per paper, in {by_paper}:")
        for doi, group in sorted(grouped.items()):
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", doi).strip("_") or "unknown"
            path = by_paper / f"{stem}.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(group)
            confirmed = sum(1 for r in group if r.get("status") == "confirmed")
            print(f"    {len(group):>4} record(s), {confirmed:>4} confirmed   {path.name}")
    csv_path = out / f"{args.name}.csv"
    json_path = out / f"{args.name}.json"

    # utf-8-sig so Excel on Windows reads the degree signs and ± correctly. The
    # properties in this dataset are full of both.
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps({
        "exported": date.today().isoformat(),
        "source": str(store.db_path()),
        "verified_only": args.verified_only,
        "columns": columns,
        "count": len(rows),
        "records": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    papers = len({r["doi"] for r in rows})
    print(f"  {len(rows)} record(s) across {papers} paper(s)")
    print(f"    {csv_path}")
    print(f"    {json_path}")
    return 0


if __name__ == "__main__":
    safely.guard(main)
