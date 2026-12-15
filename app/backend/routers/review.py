"""The review queue — the records a person actually has to decide about.

    GET  /api/review/{doi}      the queue for one paper, in the order to work through
    GET  /api/review            how much is left across every paper

Everything else in this API answers "what did the system find?". This answers a
different question: "what still needs a human, and what do they need to see to
decide?"

Why it exists. A run of the reference paper produces 62 records, of which 54 were
found independently by both extraction passes AND passed every automatic check.
Nobody needs to look at those. Showing all 62 in a table and asking a reviewer to
find the doubtful ones wastes the scarcest resource in the project — the
attention of someone who knows polymer chemistry.

The queue is short on purpose. If it ever gets long, that is a signal about the
extraction, not a reason to make the page cleverer.
"""

from fastapi import APIRouter, HTTPException

from .. import store
from ..models import Record

router = APIRouter(prefix="/api/review", tags=["review"])


# Why a record is in the queue. The key on the left is the check name written by
# the pipeline — these were read out of the code rather than guessed, because a
# name that does not match means a record appears in the queue with no
# explanation, which is worse than not flagging it.
#
# The wording on screen says what is wrong, not which check failed. "no_conflict"
# means nothing to a chemist; "the two passes read this cell differently" does.
REASONS: list[tuple[str, str, str]] = [
    ("material_in_source", "material not in the paper",
     "This material's name appears nowhere in the paper. The value is probably "
     "real but attached to a material the AI invented."),
    ("value_in_source", "value not found in the paper",
     "This number does not appear anywhere in the paper's text."),
    ("no_conflict", "the two passes disagree",
     "Reading the text and reading the table gave different values for the same "
     "material and property. One of them is wrong."),
    ("plausible_magnitude", "unlike other values for this property",
     "Far from the typical value for this property — often a misread decimal "
     "point, or a value taken from the wrong column."),
    ("material_confirmed", "material link unconfirmed",
     "A second pass could not confirm this value belongs to this material."),
    ("value_confirmed", "value unconfirmed",
     "A second pass could not confirm this value against the passage it came from."),
    ("condition_confirmed", "conditions unconfirmed",
     "A second pass could not confirm the measurement conditions."),
]


def explain(record: Record) -> list[dict]:
    """Every reason this record needs a human, worst first."""
    checks = record.checks or {}
    out = [{"check": name, "label": label, "detail": detail}
           for name, label, detail in REASONS if checks.get(name) is False]

    # A failed check with no entry above would show as an unexplained flag. Say
    # so plainly rather than leaving the reviewer to guess — and it makes a
    # forgotten REASONS entry visible instead of silent.
    known = {name for name, _, _ in REASONS}
    for name, result in checks.items():
        if result is False and name not in known:
            out.append({"check": name, "label": name.replace("_", " "),
                        "detail": "This check failed. It has no description yet."})

    # Why the trust rules held this back. This is the reason on most records now,
    # and it says something a reviewer can act on — which table the value came
    # from, or that it came from prose — rather than "one pass saw it".
    if record.trust and record.trust != "accept" and record.trust_reason:
        out.append({
            "check": "trust",
            "label": _short_reason(record.trust_reason),
            "detail": record.trust_reason[0].upper() + record.trust_reason[1:] + ".",
        })
    elif not record.trust and not record.is_confirmed():
        # Only for extractions predating the trust rules. Kept so old runs still
        # explain themselves, but it is a weak signal: it depends on the paper's
        # prose repeating its tables, which one of the ten papers does.
        out.append({
            "check": "confidence",
            "label": "seen by only one pass",
            "detail": "Only the text pass or only the table pass found this. "
                      "On papers whose prose does not restate their tables — nine "
                      "of the ten — this says very little.",
        })
    return out


def _short_reason(reason: str) -> str:
    """A few words for the badge; the full sentence goes in the detail."""
    for phrase, label in (
        ("prose only", "from the paper's text, not a table"),
        ("literature", "not this paper's own measurement"),
        ("data-sheet", "not this paper's own measurement"),
        ("how the sample was made", "a composition, not a measurement"),
        ("no sample", "not attached to any material"),
    ):
        if phrase in reason:
            return label
    return reason[:48]


def priority(record: Record) -> int:
    """Sort key — the most damaging kind of error first.

    Ordered by what a wrong record costs downstream, not by how likely it is to be
    wrong. A value attributed to a material that does not exist is worst, because
    the number itself is real and looks entirely plausible in the final dataset;
    nothing later in the pipeline would catch it.

    Values from a reference or data-sheet table come next. They are correct
    numbers, which is what makes them dangerous: recording them credits another
    paper's measurements, or a supplier's marketing figure, to these authors.
    """
    checks = record.checks or {}
    if checks.get("material_in_source") is False:
        return 0
    reason = record.trust_reason or ""
    if "literature" in reason or "data-sheet" in reason:
        return 1
    if checks.get("value_in_source") is False:
        return 2
    if checks.get("no_conflict") is False:
        return 3
    if checks.get("plausible_magnitude") is False:
        return 4
    if "how the sample was made" in reason:
        return 6          # composition metadata: real, but not a measurement
    if record.trust == "review":
        return 5
    return 7


def as_item(record: Record, samples_by_uid: dict) -> dict:
    sample = samples_by_uid.get(record.sample_uid)
    return {
        "record_id": record.record_id,
        "sample_uid": record.sample_uid,
        "sample_name": sample.sample_name if sample else record.sample_uid,
        "property": record.property,
        "property_as_written": record.property_as_written,
        "value": record.value,
        "value_original": record.value_original,
        "unit": record.unit,
        "condition": record.condition,
        "evidence": record.evidence,
        "location": record.location,
        "confidence": record.confidence,
        "conflict_with": record.conflict_with,
        "found_by": record.found_by,
        "verdict": record.verdict,
        "note": record.note,
        "reasons": explain(record),
        # Which table to show beside it, parsed from "Table 3, row ...". The
        # browser uses this to fetch the right image without guessing.
        "table_number": table_number(record),
    }


def table_number(record: Record) -> str:
    """The table this value claims to come from, or "" if it came from prose."""
    import re
    where = f"{record.location} {record.evidence}"
    match = re.search(r"table\s*(\d+)", where, re.IGNORECASE)
    return match.group(1) if match else ""


@router.get("")
def review_overview() -> dict:
    """How much reviewing is left, per paper. The front page of the queue."""
    records = store.list_records()
    by_doi: dict[str, list[Record]] = {}
    for r in records:
        by_doi.setdefault(r.doi, []).append(r)

    papers = []
    for paper in store.list_papers():
        mine = by_doi.get(paper.doi, [])
        outstanding = [r for r in mine if r.needs_review()]
        papers.append({
            "doi": paper.doi,
            "title": paper.title,
            "records": len(mine),
            "outstanding": len(outstanding),
            "reviewed": sum(1 for r in mine if r.verdict),
            # How many need nobody. Previously this counted records both passes
            # agreed on, which reads 0 for every table-only extraction — the
            # overview showed seven papers with nothing confirmed and everything
            # outstanding, which is exactly as useless as showing no queue at all.
            "confirmed": sum(1 for r in mine
                             if (r.trust == "accept" if r.trust else r.is_confirmed())),
        })

    return {
        "papers": papers,
        "totals": {
            "records": len(records),
            "outstanding": sum(p["outstanding"] for p in papers),
            "reviewed": sum(p["reviewed"] for p in papers),
        },
    }


@router.get("/{doi:path}")
def review_queue(doi: str, include_done: bool = False) -> dict:
    """The queue for one paper.

    include_done brings back records a verdict has already been recorded for, so
    a reviewer can revisit a decision. They are returned last.
    """
    paper = store.get_paper(doi)
    if paper is None:
        raise HTTPException(status_code=404, detail=f"No paper with DOI {doi}")

    records = store.list_records(doi)
    samples_by_uid = {s.sample_uid: s for s in store.list_samples(doi)}

    queue = sorted((r for r in records if r.needs_review()),
                   key=lambda r: (priority(r), r.record_id))
    done = [r for r in records if r.verdict] if include_done else []

    return {
        "doi": doi,
        "title": paper.title,
        "queue": [as_item(r, samples_by_uid) for r in queue],
        "done": [as_item(r, samples_by_uid) for r in done],
        "summary": {
            "records": len(records),
            "outstanding": len(queue),
            # The number worth showing a reviewer first: how much they do NOT
            # have to look at.
            "no_action_needed": sum(1 for r in records if not r.needs_review()),
            "reviewed": sum(1 for r in records if r.verdict),
            "confirmed": sum(1 for r in records if r.is_confirmed()),
        },
    }
