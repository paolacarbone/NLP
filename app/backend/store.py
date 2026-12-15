"""Every read from and write to the dataset happens here.

A drop-in replacement for sheets.py, backed by a SQLite file. Same function
names, same arguments, same return types — so routers, the loader script and the
tests did not have to change.

Why the move, recorded because the reasons will not be obvious later:

* Google's write quota (60/minute) is exceeded by a single re-load of a paper
  with a hundred records, which forced batching workarounds.
* Google refuses to delete every non-frozen row of a tab, so re-loading the only
  paper in the spreadsheet failed outright.
* A service-account credential file had to exist, and be kept out of git.
* Nothing worked offline, and every read needed a network round trip — which is
  why a TTL cache existed at all.
* A spreadsheet coerces types: "0,96" can silently become a date.

SQLite has none of those. It is one file next to the project, needs no
credentials, no network and no quota, and it ships with Python. The dataset is
still exported to Excel or CSV whenever anyone wants a spreadsheet — see
routers/export.py — which is how the data was actually consumed anyway.

Two behaviours are preserved deliberately, because the project depends on them:

* Metadata fields are DATA, not code. A new field in the extraction prompt must
  not require a schema change, so sample metadata is stored as JSON rather than
  as columns.
* Nothing is silently overwritten. update_fields records the previous value in
  the `edits` table before storing the new one.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .config import settings
from .models import Edit, Paper, Record, Sample

# Names kept identical to the spreadsheet tabs so error messages, the audit trail
# and the edits already recorded in the old sheet all still line up.
PAPERS = "papers"
SAMPLES = "samples"
RECORDS = "records"
EDITS = "edits"

PAPER_COLUMNS = [
    "doi", "title", "authors", "year", "journal", "n_pages", "filename",
    "date_processed", "n_samples", "n_records", "n_flagged", "review_status", "notes",
]
SAMPLE_FIXED_COLUMNS = ["sample_uid", "doi", "sample_name", "aliases",
                        "found_by", "verdict", "note"]
RECORD_COLUMNS = [
    "record_id", "doi", "sample_uid", "property", "property_as_written",
    "value", "value_original", "unit", "condition", "method", "evidence",
    "location", "found_by", "n_models", "confidence", "conflict_with", "checks",
    "trust", "trust_reason", "verdict", "note",
    "last_edited",
]
EDIT_COLUMNS = ["timestamp", "editor", "tab", "row_id", "field", "old_value", "new_value"]

TAB_COLUMNS: dict[str, list[str]] = {
    PAPERS: PAPER_COLUMNS,
    SAMPLES: SAMPLE_FIXED_COLUMNS,
    RECORDS: RECORD_COLUMNS,
    EDITS: EDIT_COLUMNS,
}

# Which column identifies a row, per table. update_fields takes this as an
# argument for compatibility with the old interface, but the mapping is fixed.
ID_COLUMN = {PAPERS: "doi", SAMPLES: "sample_uid", RECORDS: "record_id"}


SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS papers (
    doi            TEXT PRIMARY KEY,
    title          TEXT NOT NULL DEFAULT '',
    authors        TEXT NOT NULL DEFAULT '',
    year           INTEGER,
    journal        TEXT NOT NULL DEFAULT '',
    n_pages        INTEGER,
    filename       TEXT NOT NULL DEFAULT '',
    date_processed TEXT NOT NULL DEFAULT '',
    n_samples      INTEGER NOT NULL DEFAULT 0,
    n_records      INTEGER NOT NULL DEFAULT 0,
    n_flagged      INTEGER NOT NULL DEFAULT 0,
    review_status  TEXT NOT NULL DEFAULT 'not started',
    notes          TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS samples (
    sample_uid  TEXT PRIMARY KEY,
    doi         TEXT NOT NULL,
    sample_name TEXT NOT NULL DEFAULT '',
    aliases     TEXT NOT NULL DEFAULT '',
    -- Metadata is JSON, not columns, so a new extraction field needs no
    -- migration. This is the "fields are data" rule from the build plan.
    metadata    TEXT NOT NULL DEFAULT '{}',
    found_by    TEXT NOT NULL DEFAULT '',
    verdict     TEXT NOT NULL DEFAULT '',
    note        TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS records (
    record_id           TEXT PRIMARY KEY,
    doi                 TEXT NOT NULL,
    sample_uid          TEXT NOT NULL DEFAULT '',
    property            TEXT NOT NULL DEFAULT '',
    property_as_written TEXT NOT NULL DEFAULT '',
    value               TEXT NOT NULL DEFAULT '',
    -- Never updated once written. The AI's first answer, kept so a correction
    -- can always be compared against what was originally extracted.
    value_original      TEXT NOT NULL DEFAULT '',
    unit                TEXT NOT NULL DEFAULT '',
    condition           TEXT NOT NULL DEFAULT '',
    method              TEXT NOT NULL DEFAULT '',
    evidence            TEXT NOT NULL DEFAULT '',
    location            TEXT NOT NULL DEFAULT '',
    found_by            TEXT NOT NULL DEFAULT '',
    n_models            INTEGER NOT NULL DEFAULT 0,
    -- 'confirmed' when both extraction passes found this independently.
    confidence          TEXT NOT NULL DEFAULT '',
    -- What the other pass read, when they disagreed.
    conflict_with       TEXT NOT NULL DEFAULT '',
    -- 'accept', 'review' or 'reject' from pipeline/trust.py, and why in words.
    -- This, not `confidence`, decides what reaches the review queue.
    trust               TEXT NOT NULL DEFAULT '',
    trust_reason        TEXT NOT NULL DEFAULT '',
    checks              TEXT NOT NULL DEFAULT '{}',
    verdict             TEXT NOT NULL DEFAULT '',
    note                TEXT NOT NULL DEFAULT '',
    last_edited         TEXT NOT NULL DEFAULT ''
);

-- Append-only. Nothing in the application deletes from this table.
CREATE TABLE IF NOT EXISTS edits (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    editor    TEXT NOT NULL DEFAULT '',
    tab       TEXT NOT NULL,
    row_id    TEXT NOT NULL,
    field     TEXT NOT NULL,
    old_value TEXT NOT NULL DEFAULT '',
    new_value TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_samples_doi ON samples(doi);
CREATE INDEX IF NOT EXISTS idx_records_doi ON records(doi);
CREATE INDEX IF NOT EXISTS idx_records_sample ON records(sample_uid);
CREATE INDEX IF NOT EXISTS idx_edits_row ON edits(tab, row_id);
"""


# --- Connection -------------------------------------------------------------

_local = threading.local()


def db_path() -> Path:
    """Where the database lives. Configurable so tests can use a temp file.

    The configured default is relative ("data/dataset.db"), and a relative path is
    resolved against whatever directory you happened to run from. That produced two
    databases: the loader runs with cwd=app/ and wrote app/data/dataset.db, while
    doctor.py runs from the project root and created an empty data/dataset.db — then
    reported "database writable — 0 paper(s)" about a file nothing else used. A
    preflight check that inspects the wrong database cannot fail usefully.

    So a relative path is anchored to the app package, which is where the loader
    already put it. An absolute path is honoured as given, which is what tests pass.
    """
    configured = Path(getattr(settings, "db_path", "") or "data/dataset.db")
    if configured.is_absolute():
        return configured
    return (Path(__file__).resolve().parent.parent / configured).resolve()


def connect() -> sqlite3.Connection:
    """One connection per thread — sqlite3 objects are not thread-safe, and
    FastAPI serves requests from a thread pool."""
    existing = getattr(_local, "conn", None)
    if existing is not None and getattr(_local, "path", None) == str(db_path()):
        return existing

    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    migrate(conn)
    conn.commit()
    _local.conn, _local.path = conn, str(path)
    return conn


# Columns added after the first database was created. "CREATE TABLE IF NOT
# EXISTS" does nothing to a table that already exists, so a new field in SCHEMA
# never reaches an existing file — the app then fails on the next write with
# "table records has no column named ...". That happened the first time a column
# was added, on a database three hours old.
#
# Adding a column is the only schema change this project has needed, and SQLite
# does it cheaply, so the migration is just: ensure every expected column exists.
LATER_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "records": [("confidence", "TEXT NOT NULL DEFAULT ''"),
                ("conflict_with", "TEXT NOT NULL DEFAULT ''"),
                ("trust", "TEXT NOT NULL DEFAULT ''"),
                ("trust_reason", "TEXT NOT NULL DEFAULT ''")],
}


def migrate(conn: sqlite3.Connection) -> list[str]:
    """Bring an existing database up to the current schema. Returns what changed.

    Only ever ADDS columns. Nothing here drops or rewrites anything, so running
    it against an up-to-date database does nothing and running it against an old
    one cannot lose data.
    """
    applied = []
    for table, columns in LATER_COLUMNS.items():
        present = {row["name"] for row
                   in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if not present:
            continue                     # table not created yet; SCHEMA handles it
        for name, definition in columns:
            if name not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
                applied.append(f"{table}.{name}")
    if applied:
        conn.commit()
    return applied


def reset_connection() -> None:
    """Drop the cached connection. Used by tests when the path changes."""
    conn = getattr(_local, "conn", None)
    if conn is not None:
        conn.close()
    _local.conn = None
    _local.path = None


# --- Value conversion --------------------------------------------------------

def _to_cell(value: Any) -> str:
    """Text form of a value, matching what the spreadsheet stored.

    Kept byte-identical to the old behaviour so that data migrated from Sheets
    and data written fresh compare equal.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def _from_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        return {}


def _int_or_none(raw: Any) -> int | None:
    try:
        return int(str(raw).strip())
    except (ValueError, TypeError):
        return None


# --- Generic access, for compatibility with the old module ------------------

def read_rows(tab: str, use_cache: bool = True) -> list[dict[str, Any]]:
    """Every row of a table as a plain dict.

    `use_cache` is accepted and ignored: a local query is faster than the cache
    lookup it used to avoid. Callers were not changed.
    """
    conn = connect()
    rows = conn.execute(f"SELECT * FROM {_safe_table(tab)}").fetchall()
    return [dict(r) for r in rows]


def header(tab: str, use_cache: bool = True) -> list[str]:
    conn = connect()
    cols = conn.execute(f"PRAGMA table_info({_safe_table(tab)})").fetchall()
    return [c["name"] for c in cols if c["name"] != "id"]


def _safe_table(tab: str) -> str:
    """Table names come from module constants, never user input — but validate
    anyway, because this string is interpolated into SQL."""
    if tab not in TAB_COLUMNS:
        raise KeyError(f"unknown table: {tab!r}")
    return tab


def ensure_columns(tab: str, fields: list[str]) -> list[str]:
    """No-op, kept so callers do not need to change.

    Under Sheets a new metadata field meant a new column. Here metadata is JSON,
    so new fields need nothing at all — which was the point of the move.
    """
    return header(tab)


# --- Audit trail -------------------------------------------------------------

def log_edits(edits: list[Edit]) -> None:
    if not edits:
        return
    conn = connect()
    conn.executemany(
        "INSERT INTO edits (timestamp, editor, tab, row_id, field, old_value, new_value)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(e.timestamp, e.editor, e.tab, e.row_id, e.field, e.old_value, e.new_value)
         for e in edits])
    conn.commit()


def list_edits(row_id: str | None = None, tab: str | None = None) -> list[Edit]:
    conn = connect()
    sql = "SELECT * FROM edits"
    where, args = [], []
    if row_id:
        where.append("row_id = ?")
        args.append(row_id)
    if tab:
        where.append("tab = ?")
        args.append(tab)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id"
    return [Edit(timestamp=r["timestamp"], editor=r["editor"], tab=r["tab"],
                 row_id=r["row_id"], field=r["field"],
                 old_value=r["old_value"], new_value=r["new_value"])
            for r in conn.execute(sql, args).fetchall()]


# --- Generic write -----------------------------------------------------------

def update_fields(
    tab: str,
    id_column: str,
    row_id: str,
    changes: dict[str, Any],
    editor: str | None = None,
) -> dict[str, Any]:
    """Update one row's fields, logging the previous values first.

    Returns the row as it now stands. Unknown fields are ignored rather than
    silently creating anything — same contract as before.
    """
    editor = editor or settings.editor_name
    table = _safe_table(tab)
    conn = connect()

    current_row = conn.execute(
        f"SELECT * FROM {table} WHERE {_safe_column(table, id_column)} = ?",
        (str(row_id).strip(),)).fetchone()
    if current_row is None:
        raise KeyError(f"No row in '{tab}' with {id_column} = {row_id!r}")
    current = dict(current_row)

    columns = set(header(tab))
    updates, edits = {}, []
    for field, new_value in changes.items():
        if new_value is None or field not in columns:
            continue
        old_value = _to_cell(current.get(field, ""))
        new_str = _to_cell(new_value)
        if old_value == new_str:
            continue
        updates[field] = new_str
        edits.append(Edit(editor=editor, tab=tab, row_id=str(row_id),
                          field=field, old_value=old_value, new_value=new_str))
        current[field] = new_str

    if updates:
        assignments = ", ".join(f"{_safe_column(table, f)} = ?" for f in updates)
        conn.execute(
            f"UPDATE {table} SET {assignments} "
            f"WHERE {_safe_column(table, id_column)} = ?",
            [*updates.values(), str(row_id).strip()])
        conn.commit()
        log_edits(edits)
    return current


def _safe_column(table: str, column: str) -> str:
    if column not in header(table):
        raise KeyError(f"unknown column {column!r} on {table!r}")
    return column


# --- Typed accessors used by the API ----------------------------------------

def list_papers() -> list[Paper]:
    conn = connect()
    out = []
    for row in conn.execute("SELECT * FROM papers ORDER BY doi").fetchall():
        if not str(row["doi"]).strip():
            continue
        out.append(Paper(
            doi=str(row["doi"]).strip(),
            title=str(row["title"] or ""),
            authors=str(row["authors"] or ""),
            year=_int_or_none(row["year"]),
            journal=str(row["journal"] or ""),
            n_pages=_int_or_none(row["n_pages"]),
            filename=str(row["filename"] or ""),
            date_processed=str(row["date_processed"] or ""),
            n_samples=_int_or_none(row["n_samples"]) or 0,
            n_records=_int_or_none(row["n_records"]) or 0,
            n_flagged=_int_or_none(row["n_flagged"]) or 0,
            review_status=str(row["review_status"] or "not started"),  # type: ignore[arg-type]
            notes=str(row["notes"] or ""),
        ))
    return out


def get_paper(doi: str) -> Paper | None:
    """Fetched directly rather than by scanning every paper, which is what the
    spreadsheet version had to do."""
    conn = connect()
    row = conn.execute("SELECT * FROM papers WHERE doi = ?", (doi,)).fetchone()
    if row is None:
        return None
    return next((p for p in list_papers() if p.doi == doi), None)


def list_samples(doi: str | None = None) -> list[Sample]:
    conn = connect()
    sql = "SELECT * FROM samples"
    args: list[Any] = []
    if doi:
        sql += " WHERE doi = ?"
        args.append(doi)
    sql += " ORDER BY sample_uid"

    out = []
    for row in conn.execute(sql, args).fetchall():
        if not str(row["sample_uid"]).strip():
            continue
        metadata = _from_json(row["metadata"])
        out.append(Sample(
            sample_uid=str(row["sample_uid"]).strip(),
            doi=str(row["doi"] or "").strip(),
            sample_name=str(row["sample_name"] or ""),
            aliases=str(row["aliases"] or ""),
            # Empty values were dropped by the spreadsheet reader; keep that, so
            # the browser shows the same set of fields as before.
            metadata={k: str(v) for k, v in metadata.items() if str(v)},
            found_by=str(row["found_by"] or ""),
            verdict=str(row["verdict"] or ""),  # type: ignore[arg-type]
            note=str(row["note"] or ""),
        ))
    return out


def list_records(doi: str | None = None) -> list[Record]:
    conn = connect()
    sql = "SELECT * FROM records"
    args: list[Any] = []
    if doi:
        sql += " WHERE doi = ?"
        args.append(doi)
    sql += " ORDER BY record_id"

    out = []
    for row in conn.execute(sql, args).fetchall():
        if not str(row["record_id"]).strip():
            continue
        out.append(Record(
            record_id=str(row["record_id"]).strip(),
            doi=str(row["doi"] or "").strip(),
            sample_uid=str(row["sample_uid"] or ""),
            property=str(row["property"] or ""),
            property_as_written=str(row["property_as_written"] or ""),
            value=str(row["value"] or ""),
            value_original=str(row["value_original"] or ""),
            unit=str(row["unit"] or ""),
            condition=str(row["condition"] or ""),
            method=str(row["method"] or ""),
            evidence=str(row["evidence"] or ""),
            location=str(row["location"] or ""),
            found_by=str(row["found_by"] or ""),
            n_models=_int_or_none(row["n_models"]) or 0,
            confidence=str(row["confidence"] or ""),
            conflict_with=str(row["conflict_with"] or ""),
            trust=str(row["trust"] or ""),
            trust_reason=str(row["trust_reason"] or ""),
            checks=_from_json(row["checks"]),
            verdict=str(row["verdict"] or ""),  # type: ignore[arg-type]
            note=str(row["note"] or ""),
            last_edited=str(row["last_edited"] or ""),
        ))
    return out


# --- Bulk insert, used by scripts/load_from_pipeline.py ---------------------

def append_papers(papers: list[Paper]) -> int:
    if not papers:
        return 0
    conn = connect()
    conn.executemany(
        f"INSERT OR REPLACE INTO papers ({', '.join(PAPER_COLUMNS)}) "
        f"VALUES ({', '.join('?' * len(PAPER_COLUMNS))})",
        [[_to_cell(getattr(p, c, "")) for c in PAPER_COLUMNS] for p in papers])
    conn.commit()
    return len(papers)


def append_samples(samples: list[Sample]) -> int:
    """No column juggling: metadata goes in as JSON whatever fields it holds."""
    if not samples:
        return 0
    conn = connect()
    conn.executemany(
        "INSERT OR REPLACE INTO samples "
        "(sample_uid, doi, sample_name, aliases, metadata, found_by, verdict, note) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(s.sample_uid, s.doi, s.sample_name, s.aliases,
          json.dumps(s.metadata, ensure_ascii=False), s.found_by, s.verdict, s.note)
         for s in samples])
    conn.commit()
    return len(samples)


def append_records(records: list[Record]) -> int:
    if not records:
        return 0
    conn = connect()
    conn.executemany(
        f"INSERT OR REPLACE INTO records ({', '.join(RECORD_COLUMNS)}) "
        f"VALUES ({', '.join('?' * len(RECORD_COLUMNS))})",
        [[_to_cell(getattr(r, c, "")) for c in RECORD_COLUMNS] for r in records])
    conn.commit()
    return len(records)


def delete_paper_rows(doi: str) -> dict[str, int]:
    """Remove a paper and its samples and records, so it can be re-loaded cleanly.

    Three statements in one transaction. Under Sheets this needed contiguous-block
    batching to stay inside a write quota, and still failed when it would have
    emptied a tab — neither problem exists here.

    The edits table is deliberately untouched: the audit trail outlives the rows
    it describes, which is the point of having one.
    """
    conn = connect()
    counts = {}
    with conn:                                   # one transaction, rolled back on error
        for table in (RECORDS, SAMPLES, PAPERS):
            column = "doi"
            found = conn.execute(
                f"SELECT COUNT(*) AS n FROM {table} WHERE {column} = ?", (doi,)
            ).fetchone()["n"]
            conn.execute(f"DELETE FROM {table} WHERE {column} = ?", (doi,))
            counts[table] = found
    return counts


# --- Housekeeping ------------------------------------------------------------

def stats() -> dict[str, int]:
    conn = connect()
    return {tab: conn.execute(f"SELECT COUNT(*) AS n FROM {_safe_table(tab)}")
                     .fetchone()["n"]
            for tab in (PAPERS, SAMPLES, RECORDS, EDITS)}


def backup(destination: str | Path) -> Path:
    """Copy the database to another file, safely, even while it is in use.

    A spreadsheet had no equivalent — this is a one-line disaster recovery story
    for a project whose previous dataset was lost.
    """
    out = Path(destination)
    out.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(out) as target:
        connect().backup(target)
    return out
