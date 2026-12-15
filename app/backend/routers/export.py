"""Getting the dataset out — the point of the whole exercise.

    GET /api/export.csv    flat table, opens in Excel
    GET /api/export.json   structured, for programs

Each exported row is self-contained: it carries the material's description, the
measurement, the paper's DOI, and the quote or table location it came from. A
value can always be traced back to its source without opening this app.

`?verified_only=true` restricts the export to rows a person has confirmed.
"""

import csv
import io
import json
from datetime import date

from fastapi import APIRouter, Query
from fastapi.responses import Response

from .. import store

router = APIRouter(prefix="/api", tags=["export"])

# Ordered as the group asked: material identity first, then the measurement,
# then conditions, with methods and provenance after.
#
# `status` and `status_reason` come third and fourth deliberately. They carry the
# trust decision — whether this value was confirmed against the cell it cites, or
# is waiting for a person, and why — which is the one thing this project promises.
# They were missing: the exported file had `verdict`, which is the *human's* verdict
# and is empty until someone reviews a row, so all 742 rows arrived looking
# identical and equally trustworthy. Anyone opening the spreadsheet could not tell
# a confirmed value from an unconfirmed one, which is the whole distinction.
FIXED_COLUMNS = [
    "sample_id", "sample_name", "status", "status_reason", "aliases",
    "property", "value", "unit", "condition",
    "doi", "paper_title", "paper_year", "method", "property_as_written",
    "value_original", "was_corrected", "verdict", "found_by", "n_models",
    "evidence", "location",
]


def _rows(verified_only: bool) -> tuple[list[dict], list[str]]:
    papers = {p.doi: p for p in store.list_papers()}
    samples = {s.sample_uid: s for s in store.list_samples()}
    metadata_fields = sorted({k for s in samples.values() for k in s.metadata})

    rows = []
    for record in store.list_records():
        if verified_only and record.verdict != "Correct":
            continue
        paper = papers.get(record.doi)
        sample = samples.get(record.sample_uid)
        row = {
            "sample_id": record.sample_uid,
            "doi": record.doi,
            "paper_title": paper.title if paper else "",
            "paper_year": paper.year if paper else "",
            "sample_name": sample.sample_name if sample else "",
            # "confirmed" reads better than "accept" to someone who did not build
            # this; the underlying value is the trust rules' decision unchanged.
            "status": {"accept": "confirmed", "review": "needs checking"}.get(
                record.trust, record.trust or ""),
            "status_reason": record.trust_reason,
            "aliases": sample.aliases if sample else "",
            "property": record.property,
            "property_as_written": record.property_as_written,
            "value": record.value,
            "unit": record.unit,
            "condition": record.condition,
            "method": record.method,
            "value_original": record.value_original,
            "was_corrected": record.was_corrected(),
            "verdict": record.verdict,
            "found_by": record.found_by,
            "n_models": record.n_models,
            "evidence": record.evidence,
            "location": record.location,
        }
        for field in metadata_fields:
            row[f"sample_{field}"] = sample.metadata.get(field, "") if sample else ""
        rows.append(row)

    columns = FIXED_COLUMNS + [f"sample_{f}" for f in metadata_fields]
    return rows, columns


@router.get("/export.csv")
def export_csv(verified_only: bool = Query(False)) -> Response:
    rows, columns = _rows(verified_only)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    suffix = "verified" if verified_only else "all"
    filename = f"polymer_dataset_{suffix}_{date.today().isoformat()}.csv"
    # utf-8-sig so Excel on Windows reads the degree signs and ± correctly
    return Response(
        content=buffer.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/export.json")
def export_json(verified_only: bool = Query(False)) -> Response:
    rows, columns = _rows(verified_only)
    payload = {
        "exported": date.today().isoformat(),
        "verified_only": verified_only,
        "columns": columns,
        "count": len(rows),
        "records": rows,
    }
    filename = f"polymer_dataset_{date.today().isoformat()}.json"
    return Response(
        content=json.dumps(payload, indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
