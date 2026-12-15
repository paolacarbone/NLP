"""Endpoints for the materials and their descriptions (metadata).

    GET   /api/samples                   all materials, optionally one paper's
    PATCH /api/samples/{sample_uid}      edit a description field, verdict or note

The metadata dict is open by design: sending a field that does not yet exist adds
stored rather than rejected. That is how a new
description field (say "specimen_type") enters the system without a code change.
"""

from fastapi import APIRouter, HTTPException, Query

from .. import store
from ..models import SamplePatch

router = APIRouter(prefix="/api/samples", tags=["samples"])


@router.get("")
def list_samples(doi: str | None = Query(None, description="only this paper")) -> dict:
    samples = store.list_samples(doi)
    return {
        "count": len(samples),
        "metadata_fields": sorted({k for s in samples for k in s.metadata}),
        "samples": [s.model_dump() for s in samples],
    }


@router.patch("/{sample_uid:path}")
def patch_sample(sample_uid: str, patch: SamplePatch) -> dict:
    changes: dict[str, str] = {}
    for field in ("sample_name", "aliases", "verdict", "note"):
        value = getattr(patch, field)
        if value is not None:
            changes[field] = value

    # Metadata keys are columns. Create any that do not exist yet.
    if patch.metadata:
        store.ensure_columns(store.SAMPLES, list(patch.metadata))
        changes.update(patch.metadata)

    if not changes:
        raise HTTPException(status_code=400, detail="Nothing to update")

    try:
        row = store.update_fields(store.SAMPLES, "sample_uid", sample_uid,
                                   changes, editor=patch.editor)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No sample {sample_uid}")
    return {"updated": list(changes), "sample": row}
