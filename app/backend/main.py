"""The web application: API endpoints plus the static frontend.

Run it from the app directory:

    uvicorn backend.main:app --reload

Then open http://localhost:8000  — the review pages
and  http://localhost:8000/docs — an automatic, clickable API reference

The app never runs the extraction pipeline. That happens offline; this serves and
edits what is already in the spreadsheet.
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import cache, store
from .config import APP_DIR, settings
from .routers import export, papers, records, review, samples, tables

FRONTEND_DIR = APP_DIR / "frontend"

app = FastAPI(
    title="Polymer data review",
    description="Review and correct property data extracted from polymer papers.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)

# Order matters: papers has a catch-all "/api/papers/{doi:path}" which would
# otherwise swallow "/api/papers/<doi>/tables". Register the specific routes first.
app.include_router(review.router)
app.include_router(tables.router)
app.include_router(papers.router)
app.include_router(samples.router)
app.include_router(records.router)
app.include_router(export.router)


@app.get("/api/health")
def health() -> dict:
    """Is the database readable, and what is in it?

    Cheap enough to hit often now that it is a local file rather than a network
    call to Google.
    """
    try:
        counts = store.stats()
        return {
            "status": "ok",
            "database": str(store.db_path()),
            "counts": counts,
        }
    except Exception as e:  # surfaced as JSON rather than a stack trace
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": str(e),
                     "hint": f"Could not open {store.db_path()}. Check DB_PATH in "
                             ".env, and that the folder is writable."},
        )


@app.post("/api/cache/clear")
def clear_cache() -> dict:
    """Kept so any bookmark or script that calls it still works.

    Reads no longer go over the network, so there is nothing to invalidate — the
    cache exists only for the PDF table images now.
    """
    cache.invalidate_all()
    return {"cleared": True}


# --- Frontend -------------------------------------------------------------
# Mounted last so that /api/... routes always win.

if FRONTEND_DIR.exists():
    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/paper")
    def paper_page() -> FileResponse:
        """Detail page; the DOI is read from the ?doi= query string by the browser."""
        return FileResponse(FRONTEND_DIR / "paper.html")

    @app.get("/review")
    def review_page() -> FileResponse:
        """The review queue — only the records that still need a person."""
        return FileResponse(FRONTEND_DIR / "review.html")

    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
