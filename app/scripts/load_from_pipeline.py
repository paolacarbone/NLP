"""Push one paper's extraction output from the offline pipeline into the dataset.

The pipeline runs separately (see ../pipeline). It produces a merged JSON file per
paper with a sample roster and a record list. This script turns that into rows.

Usage, from the app directory:

    python scripts/load_from_pipeline.py path/to/merged.json
    python scripts/load_from_pipeline.py merged.json --doi 10.1007/x --pdf ../corpus/test_pdfs/x.pdf
    python scripts/load_from_pipeline.py merged.json --replace     # re-load, discarding old rows
    python scripts/load_from_pipeline.py merged.json --dry-run     # show what would be written

What it does beyond copying:
  * gives every sample a globally unique id ("<doi> :: <name>") so two papers using
    the same local label never collide
  * treats any sample field that is not a fixed column as metadata, so new fields
    from the prompt are stored without any schema change
  * stores the AI's value in BOTH `value` and `value_original`, so a later
    correction never destroys what was originally extracted
  * fetches title/authors/year/journal from Crossref, and page count from the PDF
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import crossref, store  # noqa: E402
from backend.config import settings  # noqa: E402
from backend.models import Paper, Record, Sample  # noqa: E402

# Fields the pipeline uses for identity/provenance rather than description.
SAMPLE_NON_METADATA = {"sample_id", "sample_name", "aliases", "found_by",
                       "verdict", "note", "doi"}

SAMPLE_ID_PREFIX = "S"
# Eight digits, not four. Four gives 10,000 slots, and 216 materials in 10,000
# slots collide with probability ~90% by the birthday argument — one collision was
# duly present, silently merging two different materials into one identifier.
# Eight digits makes that ~0.0002%, and the check in build() catches the remainder
# rather than letting it pass.
SAMPLE_ID_DIGITS = 8


def sample_uid_for(doi: str, name: str) -> str:
    """A stable identifier for one material in one paper.

    Derived from the DOI and the material's name, so the same material in the same
    paper always receives the same identifier — on this machine, on another
    machine, and on every subsequent run.

    It used to be a running number, allocated one past the highest already in the
    database. That made every reload issue fresh identifiers for materials that had
    not changed: re-running `--load` over unchanged extractions renumbered 103 of
    216 samples, rewrote 2,226 lines of the delivered dataset, and produced an
    enormous version-control diff in which nothing had actually happened. It also
    meant an identifier could not be cited — quoting "S2044" in a report was only
    true until the next run.

    The original objection to name-based keys still holds and is handled: papers
    label their materials "A" and "B", so a key built from the name alone collides
    across papers. Including the DOI scopes the name to its paper, which removes
    the collision while keeping the identifier stable.
    """
    digest = hashlib.sha1(f"{doi}::{name}".encode("utf-8")).hexdigest()
    number = int(digest[:8], 16) % (10 ** SAMPLE_ID_DIGITS)
    return f"{SAMPLE_ID_PREFIX}{number:0{SAMPLE_ID_DIGITS}d}"


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def page_count(pdf: Path | None) -> int | None:
    if not pdf or not pdf.exists():
        return None
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None
    try:
        with fitz.open(pdf) as doc:
            return doc.page_count
    except Exception:
        return None


STOPWORDS = {
    "a", "an", "and", "as", "at", "by", "для", "for", "from", "in", "of", "on", "or",
    "the", "to", "with", "their", "its", "this", "that", "into", "using", "via",
}


def _words(text: str) -> set[str]:
    cleaned = "".join(c.lower() if c.isalnum() else " " for c in text)
    return {w for w in cleaned.split() if len(w) > 3 and w not in STOPWORDS}


def find_pdf(doi: str, hint: str | None, title: str = "") -> Path | None:
    """Locate the source PDF.

    Order of attempts: an explicit --pdf path; a filename containing the DOI tail;
    then a filename whose words overlap the Crossref title. The last one matters
    because the corpus filenames are paper titles, not DOIs.
    """
    if hint:
        p = Path(hint)
        return p if p.is_absolute() else (Path.cwd() / p).resolve()

    folder = settings.pdf_path
    if not folder.exists():
        return None
    pdfs = list(folder.glob("*.pdf"))

    tail = doi.split("/")[-1].lower()
    for pdf in pdfs:
        if tail and tail in pdf.name.lower():
            return pdf

    title_words = _words(title)
    if not title_words:
        return None
    best, best_score = None, 0.0
    for pdf in pdfs:
        overlap = title_words & _words(pdf.stem)
        score = len(overlap) / len(title_words)
        if score > best_score:
            best, best_score = pdf, score
    return best if best_score >= 0.5 else None


def unique_uid(doi: str, name: str, used: dict[str, str]) -> str:
    """The stable identifier, with the vanishingly rare collision resolved.

    Two different materials in one paper could in principle hash to the same
    number. Rather than let that silently merge two materials, the name is salted
    and re-hashed until it does not collide — deterministically, so the resolution
    is itself reproducible.

    The loop is bounded. An unbounded one hangs forever if hashing ever degenerates
    — which a test that forced every name onto the same identifier duly proved, by
    never terminating. A loader that hangs is worse than one that stops and says
    why, so after a fixed number of attempts it raises.
    """
    uid = sample_uid_for(doi, name)
    for salt in range(1, 1000):
        if uid not in used or used[uid] == name:
            break
        uid = sample_uid_for(doi, f"{name}#{salt}")
    else:
        raise ValueError(
            f"could not find a free identifier for {name!r} in {doi} after 1000 "
            "attempts — SAMPLE_ID_DIGITS is too small, or hashing is degenerate.")
    used[uid] = name
    return uid


def build(data: dict, doi: str, pdf: Path | None) -> tuple[Paper, list[Sample], list[Record]]:
    doi = crossref.clean_doi(doi)
    uid_of: dict[str, str] = {}

    samples: list[Sample] = []
    used: dict[str, str] = {}
    for raw in data.get("samples", []):
        name = as_text(raw.get("sample_name") or raw.get("sample_id")).strip()
        if not name:
            continue
        uid = unique_uid(doi, name, used)

        # Records may refer to the material by its name or by any alias, so every
        # form maps to the same identifier.
        aliases = raw.get("aliases") or []
        if isinstance(aliases, str):
            aliases = [a.strip() for a in aliases.split(";") if a.strip()]
        for form in [name, as_text(raw.get("sample_id")).strip(), *aliases]:
            if form:
                uid_of[form] = uid

        metadata = {
            key: as_text(value)
            for key, value in raw.items()
            # Leading underscore marks the pipeline's own bookkeeping, which must
            # not become a column in the dataset.
            if key not in SAMPLE_NON_METADATA and not key.startswith("_")
            and as_text(value).strip() and as_text(value).strip() != "not_reported"
        }
        samples.append(Sample(
            sample_uid=uid,
            doi=doi,
            sample_name=name,
            aliases="; ".join(str(a) for a in aliases),
            metadata=metadata,
            found_by=as_text(raw.get("found_by")),
        ))

    # A material a record names but the roster does not list still gets a sample.
    #
    # The roster is built from the paper's tables, so a material discussed only in
    # the prose is absent from it — Gobetti argues about PE 100 and PE100 + R-LDPE
    # without tabulating either. Records naming those found no match, had their
    # sample_uid blanked, and arrived in the exported spreadsheet with no material
    # at all: 31 rows reading "density, 0,95 ± 0,01" against nothing, and marked
    # confirmed, because the trust rules had checked the value and knew nothing
    # about this join. A measurement with no material is not a usable record, and
    # the name was never missing — it was in the record the whole time.
    for raw in data.get("records", []):
        named = as_text(raw.get("sample_id") or raw.get("sample_name")).strip()
        if not named or named in uid_of:
            continue
        uid = unique_uid(doi, named, used)
        uid_of[named] = uid
        samples.append(Sample(
            sample_uid=uid,
            doi=doi,
            sample_name=named,
            aliases="",
            metadata={},
            found_by="named in a record, not in the paper's tables",
        ))

    records: list[Record] = []
    for i, raw in enumerate(data.get("records", []), start=1):
        local = as_text(raw.get("sample_id") or raw.get("sample_name")).strip()

        # `found_by` arrives as a list from a single pass and as a comma-separated
        # string from combine.py ("tables, text"). Counting len() on the string form
        # made every record look like it came from one source, which hides the
        # agreement between the two passes — a genuine trust signal.
        found_by = raw.get("found_by")
        if isinstance(found_by, (list, tuple)):
            sources = [str(s).strip() for s in found_by if str(s).strip()]
        else:
            sources = [s.strip() for s in as_text(found_by).split(",") if s.strip()]
        n_models = len(sources)

        value = as_text(raw.get("value"))
        records.append(Record(
            # "::" not "#": a '#' in an id becomes a URL fragment marker and would
            # break every request the browser makes for that record.
            record_id=f"{doi}::r{i:04d}",
            doi=doi,
            # An unmatched name leaves this empty rather than inventing an id, so
            # the gap shows up in the app instead of looking like a real material.
            sample_uid=uid_of.get(local, ""),
            property=as_text(raw.get("property")),
            property_as_written=as_text(raw.get("property_as_written") or raw.get("property")),
            value=value,
            value_original=value,       # frozen copy of what the AI extracted
            unit=as_text(raw.get("unit")),
            condition=as_text(raw.get("condition")),
            method=as_text(raw.get("method")),
            evidence=as_text(raw.get("evidence") or raw.get("evidence_quote")),
            location=as_text(raw.get("location") or raw.get("location_hint")),
            found_by=", ".join(sources),
            n_models=n_models,
            # Set by combine.py: "confirmed" when the text pass and the table pass
            # found this value independently. Dropping it here would leave the
            # review page unable to tell which records need a human — which is
            # most of what the review page is for.
            confidence=as_text(raw.get("confidence")),
            conflict_with=as_text(raw.get("conflict_with")),
            # What the trust rules decided, and why. Without these the review queue
            # falls back to the old rule and every record looks doubtful: the first
            # load of the table-only corpus put all 317 records in the queue, which
            # is the same as queueing none.
            trust=as_text(raw.get("trust")),
            trust_reason=as_text(raw.get("trust_reason")),
            # Carry the validation results through. Discarding them here would throw
            # away the whole point of the checking stage: the reviewer would see
            # "not checked" against records the pipeline had already verified.
            checks=raw.get("checks") or {},
        ))

    bib = crossref.lookup(doi)
    paper = Paper(
        doi=doi,
        title=as_text(bib["title"]),
        authors=as_text(bib["authors"]),
        year=bib["year"] if isinstance(bib["year"], int) else data.get("paper", {}).get("year"),
        journal=as_text(bib["journal"]),
        n_pages=page_count(pdf),
        filename=pdf.name if pdf else "",
        date_processed=date.today().isoformat(),
        n_samples=len(samples),
        n_records=len(records),
        n_flagged=sum(1 for r in records if r.is_flagged()),
        review_status="not started",
    )
    # Two different materials must never share an identifier. A collision here
    # would silently merge them in the dataset, attaching one material's
    # measurements to another — the exact class of error this project exists to
    # prevent, arriving through the back door of an identifier scheme.
    clash = {}
    for sample in samples:
        if sample.sample_uid in clash and clash[sample.sample_uid] != sample.sample_name:
            raise ValueError(
                f"two materials share the identifier {sample.sample_uid}: "
                f"{clash[sample.sample_uid]!r} and {sample.sample_name!r}. "
                "Widen SAMPLE_ID_DIGITS.")
        clash[sample.sample_uid] = sample.sample_name

    return paper, samples, records


def main() -> int:
    parser = argparse.ArgumentParser(description="Load pipeline output into the dataset.")
    parser.add_argument("json_file", help="merged JSON produced by the pipeline")
    parser.add_argument("--doi", help="DOI, if the JSON does not contain one")
    parser.add_argument("--pdf", help="path to the source PDF (for the page count)")
    parser.add_argument("--replace", action="store_true",
                        help="delete existing rows for this DOI first")
    parser.add_argument("--dry-run", action="store_true", help="print, do not write")
    args = parser.parse_args()

    path = Path(args.json_file)
    if not path.exists():
        print(f"ERROR: no such file: {path}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))

    doi = crossref.clean_doi(args.doi or data.get("paper", {}).get("doi", ""))
    if not doi:
        print("ERROR: no DOI in the JSON — pass one with --doi")
        return 1

    # Look up the title first so the PDF can be matched by name; the result is
    # cached, so build() reuses it without a second request.
    bib = crossref.lookup(doi)
    pdf = find_pdf(doi, args.pdf, as_text(bib.get("title")))
    paper, samples, records = build(data, doi, pdf)

    print(f"DOI        : {paper.doi}")
    print(f"Title      : {paper.title or '(Crossref returned nothing — fill in by hand)'}")
    print(f"Authors    : {paper.authors or '(none)'}")
    print(f"Year       : {paper.year}   Journal: {paper.journal or '(none)'}")
    print(f"PDF        : {pdf.name if pdf else '(not found — page count blank)'}"
          f"{f'  ({paper.n_pages} pages)' if paper.n_pages else ''}")
    print(f"Samples    : {len(samples)}")
    print(f"Records    : {len(records)}")
    checked = sum(1 for r in records if r.checks)
    if checked:
        print(f"Checked    : {checked} record(s) carry validation results, "
              f"{paper.n_flagged} flagged for review")
    else:
        print("Checked    : none — run pipeline/validate.py before loading, "
              "or reviewers will see everything as unchecked")
    meta_fields = sorted({k for s in samples for k in s.metadata})
    print(f"Metadata   : {', '.join(meta_fields) or '(none)'}")
    unlinked = [r.record_id for r in records if not r.sample_uid]
    if unlinked:
        print(f"WARNING    : {len(unlinked)} record(s) have no sample — check the JSON")

    if args.dry_run:
        print("\nDry run — nothing written.")
        return 0

    # Never let a failed lookup erase metadata that is already recorded. Crossref
    # is a network call, and re-loading a paper on a machine without access — or
    # during an outage — returned blank title, authors, year and journal, which
    # then overwrote seven papers' worth of correct bibliographic data. Extraction
    # results are cheap to recompute; a title fetched once and lost is not.
    existing = store.get_paper(doi)
    if existing:
        for field in ("title", "authors", "journal", "year", "n_pages", "filename"):
            if not getattr(paper, field, None) and getattr(existing, field, None):
                setattr(paper, field, getattr(existing, field))
                print(f"  kept existing {field} — the lookup returned nothing")

    if args.replace:
        removed = store.delete_paper_rows(doi)
        print(f"\nReplaced   : removed {removed} existing row(s)")
    elif store.get_paper(doi):
        print(f"\nERROR: {doi} is already loaded. Use --replace to overwrite it.")
        return 1

    n_papers = store.append_papers([paper])
    n_samples = store.append_samples(samples)
    n_records = store.append_records(records)
    print(f"\nWritten    : {n_papers} paper, {n_samples} samples, {n_records} records")
    print(f"Stored in {store.db_path()} — open the review page to check it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
