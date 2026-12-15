"""The shape of the data, defined once.

These classes are the contract between the spreadsheet, the API and the browser.
Two design rules from docs/BUILD_PLAN.md are enforced here:

1. Metadata fields are DATA, not code. A Sample carries an open `metadata` dict,
   so a new field (e.g. "specimen_type") needs no change to this file or to the
   database — only to the extraction prompt.
2. Nothing is silently overwritten. A Record keeps `value_original` (what the AI
   first said) alongside `value` (the current, possibly corrected figure), and
   every change is also appended to the edits log.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# The verdicts a reviewer can choose. Kept here so the API and the dropdown in
# the browser can never drift apart.
Verdict = Literal[
    "",
    "Correct",
    "Wrong value",
    "Wrong sample",
    "Wrong condition",
    "Wrong unit/method",
    "Not a real fact",
    "Duplicate",
    "Unsure",
]

ReviewStatus = Literal["not started", "in progress", "complete"]


class Paper(BaseModel):
    """One processed paper — a row on the main page."""

    doi: str
    title: str = ""
    authors: str = ""            # semicolon-separated, as stored in the sheet
    year: int | None = None
    journal: str = ""
    n_pages: int | None = None
    filename: str = ""           # the PDF this came from
    date_processed: str = ""     # ISO date string
    n_samples: int = 0
    n_records: int = 0
    n_flagged: int = 0           # records failing at least one automatic check
    review_status: ReviewStatus = "not started"
    notes: str = ""


class Sample(BaseModel):
    """One material measured in a paper."""

    # A plain running number ("S0001"), not a name-based key. Requested by the
    # group: a concatenation like "10.1016/x :: B" carries no information, because
    # papers routinely label their materials "A" and "B".
    sample_uid: str
    doi: str
    sample_name: str             # the label the paper uses, usually in its tables
    aliases: str = ""            # other names for the same material, semicolon-separated
    metadata: dict[str, str] = Field(default_factory=dict)
    found_by: str = ""           # which models proposed this sample
    verdict: Verdict = ""
    note: str = ""


class Record(BaseModel):
    """One measured value, tied to a sample."""

    record_id: str
    doi: str
    sample_uid: str
    # Two names on purpose: the canonical one groups equivalent quantities across
    # papers, the printed one keeps the record traceable to what the table said.
    property: str = ""           # normalised, e.g. "strain hardening modulus"
    property_as_written: str = ""  # exactly as printed, e.g. "<Gp>"
    value: str = ""              # current value (may have been corrected)
    value_original: str = ""     # what the AI first extracted; never edited
    unit: str = ""
    condition: str = ""
    method: str = ""
    evidence: str = ""           # verbatim quote, for prose-derived values
    location: str = ""           # e.g. "Table 3, row R-HDPE 8"
    found_by: str = ""
    n_models: int = 0
    # "confirmed"  — the text pass and the table pass found this independently.
    # "single_pass" — only one of them did.
    #
    # SUPERSEDED by `trust`. Kept because older extractions carry it, but it is no
    # longer what decides the queue. "Both passes agreed" only means anything when
    # a paper's prose restates its tables, which one of the ten papers does; on the
    # rest it marked almost everything as doubtful and the queue became useless.
    confidence: str = ""
    # What the trust rules made of this record: "accept", "review" or "reject".
    # Set by pipeline/trust.py from where the value came and whether its sample is
    # named in the paper — see docs/Paper_Observations.md for why that replaced
    # cross-pass agreement.
    trust: str = ""
    # Why, in words a reviewer can act on: "from a table of literature or
    # data-sheet values, not this paper's measurements".
    trust_reason: str = ""
    # Every value the two passes proposed for this material and property, when
    # they disagreed. Without it the review page can say "the passes disagree"
    # but not what about — which is the only thing a reviewer needs to decide.
    conflict_with: str = ""
    checks: dict[str, Any] = Field(default_factory=dict)
    verdict: Verdict = ""
    note: str = ""
    last_edited: str = ""

    def is_confirmed(self) -> bool:
        return self.confidence == "confirmed"

    def needs_review(self) -> bool:
        """Whether a human should look at this before it is trusted.

        Driven by `trust` where the extraction has it. "accept" means the value was
        read from a results table for a sample named in the paper, and needs
        nobody; "review" means a real sample whose value came from prose, a recipe
        or a reference table; "reject" never reaches the queue because it is not
        loaded at all.

        The older rule — anything only one pass saw — is the fallback for
        extractions predating `trust`. It was abandoned because it depended on a
        paper's prose repeating its tables, and only one paper in the corpus does
        that: on the others it flagged nearly every record, which is the same as
        flagging none.

        A verdict already recorded means someone has looked, so it drops out.
        """
        if self.verdict:
            return False
        if self.trust:
            return self.trust != "accept" or self.is_flagged()
        return self.is_flagged() or not self.is_confirmed()

    # NOTE: these are plain methods, not @property, on purpose. This class has a
    # field called `property` (to match the spreadsheet column), which shadows the
    # built-in `property` decorator inside the class body. Do not "tidy" these into
    # properties — it raises TypeError at import time.
    def was_corrected(self) -> bool:
        """True if a reviewer changed the value the AI first extracted."""
        return bool(self.value_original) and self.value != self.value_original

    def is_flagged(self) -> bool:
        """True if any automatic check did not pass."""
        return any(v is False for v in self.checks.values())


class Edit(BaseModel):
    """One row of the audit trail."""

    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    editor: str = "unknown"
    tab: Literal["papers", "samples", "records"]
    row_id: str                  # doi, sample_uid or record_id
    field: str
    old_value: str = ""
    new_value: str = ""


# --- Payloads sent from the browser when editing ---

class RecordPatch(BaseModel):
    """Any subset of editable fields on a record."""

    property: str | None = None
    value: str | None = None
    unit: str | None = None
    condition: str | None = None
    method: str | None = None
    verdict: Verdict | None = None
    note: str | None = None
    editor: str | None = None    # who is making the change (no login, so declared)


class SamplePatch(BaseModel):
    sample_name: str | None = None
    aliases: str | None = None
    metadata: dict[str, str] | None = None
    verdict: Verdict | None = None
    note: str | None = None
    editor: str | None = None


class PaperPatch(BaseModel):
    review_status: ReviewStatus | None = None
    notes: str | None = None
    editor: str | None = None
