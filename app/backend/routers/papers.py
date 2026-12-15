"""Endpoints for the main page (list of papers) and one paper's overview.

    GET   /api/papers            every processed paper, one per row on the main page
    GET   /api/papers/{doi}      one paper, with its samples and records
    PATCH /api/papers/{doi}      review status / notes
"""

from fastapi import APIRouter, HTTPException

from .. import store
from ..models import PaperPatch

router = APIRouter(prefix="/api/papers", tags=["papers"])


@router.get("")
def list_papers() -> dict:
    """The main table. Counts come from the paper row, refreshed on load."""
    papers = store.list_papers()
    return {
        "count": len(papers),
        "papers": [p.model_dump() for p in papers],
        "totals": {
            "papers": len(papers),
            "samples": sum(p.n_samples for p in papers),
            "records": sum(p.n_records for p in papers),
            "flagged": sum(p.n_flagged for p in papers),
        },
    }


@router.get("/{doi:path}")
def get_paper(doi: str) -> dict:
    """One paper with everything the detail page needs, in a single request.

    Returned in one call on purpose: three separate requests would mean three
    Sheets reads and a visibly slow page.
    """
    paper = store.get_paper(doi)
    if paper is None:
        raise HTTPException(status_code=404, detail=f"No paper with DOI {doi}")

    samples = store.list_samples(doi)
    records = store.list_records(doi)

    # Column order for the samples table: fixed fields first, then whichever
    # metadata fields actually carry data for this paper.
    metadata_fields = sorted({k for s in samples for k in s.metadata})

    return {
        "paper": paper.model_dump(),
        "metadata_fields": metadata_fields,
        "samples": [s.model_dump() for s in samples],
        "records": [
            {**r.model_dump(), "was_corrected": r.was_corrected(), "is_flagged": r.is_flagged()}
            for r in records
        ],
        "summary": {
            "samples": len(samples),
            "records": len(records),
            "flagged": sum(1 for r in records if r.is_flagged()),
            "corrected": sum(1 for r in records if r.was_corrected()),
            "reviewed": sum(1 for r in records if r.verdict),
            "single_model": sum(1 for r in records if r.n_models == 1),
        },
    }


@router.patch("/{doi:path}")
def patch_paper(doi: str, patch: PaperPatch) -> dict:
    if store.get_paper(doi) is None:
        raise HTTPException(status_code=404, detail=f"No paper with DOI {doi}")
    changes = patch.model_dump(exclude_none=True, exclude={"editor"})
    if not changes:
        raise HTTPException(status_code=400, detail="Nothing to update")
    row = store.update_fields(store.PAPERS, "doi", doi, changes, editor=patch.editor)
    return {"updated": list(changes), "paper": row}
