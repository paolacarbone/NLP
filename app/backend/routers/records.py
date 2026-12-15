"""Endpoints for the measurements — the table people actually correct.

    GET   /api/records                    all records, filterable
    PATCH /api/records/{record_id}        edit one record (value, verdict, note...)
    GET   /api/records/{record_id}/history      what has been changed, and by whom

Every edit is written to the audit tab before the new value is stored, and the
AI's original value stays in `value_original` untouched. Nothing here can
destroy the extracted data.
"""

from fastapi import APIRouter, HTTPException, Query

from .. import store
from ..models import RecordPatch

router = APIRouter(prefix="/api/records", tags=["records"])

EDITABLE = {"property", "value", "unit", "condition", "method", "verdict", "note"}


@router.get("")
def list_records(
    doi: str | None = Query(None, description="only this paper"),
    sample_uid: str | None = Query(None, description="only this material"),
    flagged: bool | None = Query(None, description="true = failed a check"),
    unreviewed: bool | None = Query(None, description="true = no verdict yet"),
    single_model: bool | None = Query(None, description="true = only one model found it"),
) -> dict:
    records = store.list_records(doi)
    if sample_uid:
        records = [r for r in records if r.sample_uid == sample_uid]
    if flagged is not None:
        records = [r for r in records if r.is_flagged() is flagged]
    if unreviewed is not None:
        records = [r for r in records if bool(r.verdict) is not unreviewed]
    if single_model is not None:
        records = [r for r in records if (r.n_models == 1) is single_model]
    return {
        "count": len(records),
        "records": [
            {**r.model_dump(), "was_corrected": r.was_corrected(), "is_flagged": r.is_flagged()}
            for r in records
        ],
    }


@router.patch("/{record_id:path}")
def patch_record(record_id: str, patch: RecordPatch) -> dict:
    changes = {
        field: value
        for field, value in patch.model_dump(exclude_none=True, exclude={"editor"}).items()
        if field in EDITABLE
    }
    if not changes:
        raise HTTPException(status_code=400, detail="Nothing to update")

    # A measurement with no value is worse than a wrong one: nothing downstream
    # flags it, it exports as an empty cell, and the record still claims to be a
    # measurement. If a value is genuinely not there, the verdict fields say so.
    # The browser refuses this too, but the API is what actually guards the data.
    if "value" in changes and not str(changes["value"]).strip():
        raise HTTPException(
            status_code=400,
            detail="A measurement cannot have a blank value. Set a verdict of "
                   "'Not a real fact' instead if there is nothing to record.")

    # Stamp when the row was last touched, so the table can show it.
    from datetime import datetime
    changes["last_edited"] = datetime.now().isoformat(timespec="seconds")

    try:
        row = store.update_fields(store.RECORDS, "record_id", record_id,
                                   changes, editor=patch.editor)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No record {record_id}")
    return {"updated": [f for f in changes if f != "last_edited"], "record": row}


@router.get("/{record_id:path}/history")
def record_history(record_id: str) -> dict:
    """The audit trail for one record — every change, oldest first."""
    edits = [
        e for e in store.read_rows(store.EDITS)
        if str(e.get("row_id", "")).strip() == record_id
    ]
    return {"record_id": record_id, "count": len(edits), "edits": edits}
