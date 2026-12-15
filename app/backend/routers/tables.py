"""The tables printed in a paper, served as images plus their raw text.

    GET /api/papers/{doi}/tables                  list of tables in the paper
    GET /api/papers/{doi}/tables/{index}/image    that table, cropped from the PDF

Nothing here depends on the extraction pipeline: it reads the source PDF directly,
so a reviewer can always compare an extracted value against the printed table.
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from .. import cache, pdf_tables, store
from ..config import settings

router = APIRouter(prefix="/api/papers", tags=["tables"])


def _pdf_path(doi: str):
    paper = store.get_paper(doi)
    if paper is None:
        raise HTTPException(status_code=404, detail=f"No paper with DOI {doi}")
    if not paper.filename:
        raise HTTPException(
            status_code=404,
            detail="No PDF filename recorded for this paper. Re-run the loader with --pdf.",
        )
    path = settings.pdf_path / paper.filename
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"PDF not found at {path}. Check PDF_DIR in .env.",
        )
    return path


def _regions(doi: str) -> list[pdf_tables.TableRegion]:
    """Cached, because scanning a PDF for captions on every request is wasteful."""
    path = _pdf_path(doi)
    return cache.get_or_load(
        f"tables:{doi}",
        lambda: pdf_tables.find_tables(path),
        ttl=3600,  # the PDF does not change while the app runs
    )


@router.get("/{doi:path}/tables")
def list_tables(doi: str) -> dict:
    regions = _regions(doi)
    return {
        "doi": doi,
        "count": len(regions),
        "tables": [r.to_dict(i) for i, r in enumerate(regions)],
    }


@router.get("/{doi:path}/tables/{index}/image")
def table_image(doi: str, index: int) -> Response:
    regions = _regions(doi)
    if index < 0 or index >= len(regions):
        raise HTTPException(status_code=404, detail=f"No table at index {index}")

    key = f"tableimg:{doi}:{index}"
    png = cache.get_or_load(
        key,
        lambda: pdf_tables.render_table(_pdf_path(doi), regions[index]),
        ttl=3600,
    )
    if not png:
        raise HTTPException(status_code=500, detail="Could not render this table")
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600"})
