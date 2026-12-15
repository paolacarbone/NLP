# The review app

A small web app for checking and correcting the extracted data.

```
pipeline (offline, ../pipeline)  ──►  data/dataset.db  ──►  FastAPI  ──►  browser
```

The extraction pipeline is **not** part of this app. It runs separately, writes
JSON into `../experiments/`, and `scripts/load_from_pipeline.py` puts that into the
database. The app only reads, shows and edits what is already there — so it works
whether or not the pipeline is running.

```bash
cd app
uvicorn backend.main:app --reload      # then open http://localhost:8000
```

Setup, including the model, is in [`../README.md`](../README.md).

## backend/

| File | Purpose |
|---|---|
| `main.py` | Builds the FastAPI app, CORS, routers, serves the frontend |
| `config.py` | Reads `.env` into a typed settings object |
| `models.py` | `Paper`, `Sample`, `Record`, `Edit` — and `Record.needs_review()`, which decides what reaches the queue |
| `store.py` | Everything that touches the database. One SQLite file, thread-local connections, `migrate()` for columns added later |
| `cache.py` | Short TTL cache in front of the store |
| `crossref.py` | DOI → title, authors, year, journal. Never asks a model for bibliographic data |
| `pdf_tables.py` | Finds each table in a PDF and rebuilds its rows and columns from where the words sit on the page |

`pdf_tables.py` lives here rather than in `pipeline/` because the app needs it too
— it renders the picture of a table shown beside a record under review.

## backend/routers/

| File | Endpoints |
|---|---|
| `papers.py` | `GET /api/papers`, `GET /api/papers/{doi}` |
| `samples.py` | `GET/PATCH /api/papers/{doi}/samples` |
| `records.py` | `GET/PATCH /api/papers/{doi}/records` — values, verdicts, notes |
| `review.py` | `GET /api/review`, `GET /api/review/{doi}` — the queue, with a reason on every item |
| `tables.py` | Table images, so a reviewer can see the source beside the value |
| `export.py` | `GET /api/export.csv`, `GET /api/export.json` |

## frontend/

Plain HTML, CSS and JavaScript — no framework, no build step.

| File | Purpose |
|---|---|
| `index.html` · `js/papers.js` | The list of processed papers |
| `paper.html` · `js/paper-detail.js` | One paper: its materials and measurements, editable |
| `review.html` · `js/review.js` | The queue — one record at a time, keyboard-driven |
| `js/api.js` | `fetch` wrappers. `safePath()` escapes `#` and `?`, which `encodeURI` leaves alone |
| `js/utils.js` | `esc()` for anything rendered, and `debounceEach()` — one timer per cell, because a shared timer silently dropped an edit whenever the reviewer moved rows |

## Database

One SQLite file, `data/dataset.db`, created on first use. Four tables:

| Table | One row per | Notes |
|---|---|---|
| `papers` | paper | DOI, bibliographic data, counts, review status |
| `samples` | material | `sample_uid` is `doi :: local name`; metadata is JSON, so new fields need no schema change |
| `records` | measurement | property, value, unit, condition, method, location, `trust` and `trust_reason` |
| `edits` | change | timestamp, editor, field, old value, new value — append-only |

Two rules the layout exists to enforce:

- **Metadata fields are data, not code.** A new sample field needs no migration.
- **Nothing is overwritten silently.** Every change appends to `edits`, so the
  original extraction is always recoverable.

It replaced a Google Sheet in August 2026. The sheet needed a service account and
a credential file, rate-limited long runs, and refused to delete the last row of a
tab. The whole dataset is now one file you can copy:

```bash
cp app/data/dataset.db ~/Desktop/dataset-$(date +%F).db
```

## Tests

```bash
python -m pytest app/tests -q
```

`test_store.py` (the datastore), `test_api.py` (endpoints against a temporary
database), `test_review.py` (what reaches the queue and why), and
`test_frontend_logic.py`, which runs the three browser functions that decide
whether an edit survives — through `node`, skipped if it isn't installed.
