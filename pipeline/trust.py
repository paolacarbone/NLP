"""Deciding which extracted records can be trusted, and why.

This replaces `--strict`, which kept a record only when the text pass and the
table pass independently found the same measurement. That rule scored 100% on the
Gobetti paper and then returned 4 records on the next paper and 0 on the one after
— not because extraction failed, but because it asked for something most papers
cannot supply. Of ten papers in the corpus:

  * four have a results table at all;
  * ONE has prose that repeats its tables (Gobetti, 71 of 110 values restated).

So "both passes agree" is a proxy for correctness that works on one paper in ten.
See docs/Paper_Observations.md for the survey behind that.

What replaces it is provenance: where a value came from, and whether the sample it
belongs to is real. Two questions, asked separately, because they fail separately.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------
# Is the sample real?
# --------------------------------------------------------------------------

def _pattern(name: str) -> re.Pattern | None:
    """Match a sample name allowing for however the PDF spaced it.

    Tolerant about whitespace, strict about boundaries. Both halves matter and
    each was learned the hard way:

    * Tolerant, because "PE100 + 5% R-LDPE" is printed with varying spacing and a
      literal search misses it — rejecting a real material.
    * Strict, because normalising the text down to bare alphanumerics makes
      "R-HDPE 1  0.96" contain "rhdpe10", so a fabricated "R-HDPE 10" is found in
      a paper that never mentions it. That is worse: it launders an invented name
      into a verified one.
    """
    words = " ".join(str(name or "").lower().split()).split(" ")
    if not words or not words[0]:
        return None
    body = r"\s*".join(re.escape(w) for w in words)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])")


def appears_in(name: str, paper_text: str) -> bool:
    """Is this sample name actually written somewhere in the paper?"""
    pattern = _pattern(name)
    if pattern is None:
        return False
    return pattern.search(re.sub(r"[ \t ]+", " ", paper_text.lower())) is not None


PLACEHOLDERS = {"unresolved", "unknown", "n/a", "na", "none", "not reported", ""}


def check_names(names, paper_text: str) -> dict[str, bool]:
    """Which of these sample names the paper actually contains.

    On the Gobetti run this separated the 21 real materials from the nine the
    model invented — `R-HDPE 9` through `R-HDPE 14`, `HDPE 9`, `10`, `11` — in a
    paper that describes eleven. Every record carrying one of those names was
    wrong, so the check is worth its weight regardless of what else is done.
    """
    return {n: (str(n).strip().lower() not in PLACEHOLDERS and appears_in(n, paper_text))
            for n in {str(x) for x in names}}


# --------------------------------------------------------------------------
# What kind of table is this?
# --------------------------------------------------------------------------
#
# Four kinds occur in the corpus and only one holds the paper's own measurements.
# Treating them alike means recording a supplier's data sheet, or another paper's
# literature values, as this paper's results — and they pass every check the
# system has, because they genuinely are printed in the paper.
#
# Captions announce the kind in plain language, so this needs no model.

RECIPE_WORDS = ("list of compounds", "amounts of blending", "blending partners",
                "formulation", "recipe", "nomenclature", "sample nomenclature",
                "composition of the", "blends prepared")
KEY_WORDS = ("used materials", "sample specifications", "abbreviation",
             "materials used", "list of materials")
REFERENCE_WORDS = ("data are taken from", "taken from", "typical ranges",
                   "technical data sheet", "data sheets", "datasheet",
                   "literature", "reported in the literature", "overview of relevant properties")

RESULTS = "results"
RECIPE = "recipe"
MATERIALS_KEY = "materials_key"
REFERENCE = "reference"

USE_FOR_MEASUREMENTS = {RESULTS}
USE_FOR_ROSTER = {RECIPE, MATERIALS_KEY, RESULTS}


def classify_table(caption: str) -> str:
    """What a table is for, from its caption.

    Order matters. A materials key often also says "materials", and a reference
    table often also says "properties", so the most specific wording is tested
    first and the generic `results` is what remains.
    """
    text = " ".join(str(caption or "").lower().split())
    if any(w in text for w in REFERENCE_WORDS):
        return REFERENCE
    if any(w in text for w in KEY_WORDS):
        return MATERIALS_KEY
    if any(w in text for w in RECIPE_WORDS):
        return RECIPE
    return RESULTS


def describe_table(kind: str) -> str:
    return {
        RESULTS: "measurements made in this study",
        RECIPE: "how the samples were made — composition, not results",
        MATERIALS_KEY: "a key mapping descriptions to abbreviations",
        REFERENCE: "values from other sources — literature or supplier data sheets",
    }.get(kind, kind)


# --------------------------------------------------------------------------
# The decision
# --------------------------------------------------------------------------

ACCEPT = "accept"
REVIEW = "review"
REJECT = "reject"


# A table's caption is not always a single answer. Gobetti's Table 1 is captioned
# "Recipe, density, Melt Volume Rate MVR and Melt Flow Rate MFR of tested
# materials" — one half composition, the other half measurements, in the same
# grid. Classifying the whole table as a recipe demoted 22 real density and MVR
# values; classifying it as results would have admitted the masterbatch loadings
# as though they were measured.
#
# So the table's kind decides the default and the property decides the exception:
# a composition figure is metadata wherever it is printed, and a measured property
# is a measurement even when it shares a table with a recipe.
COMPOSITION_PROPERTY = re.compile(
    r"\b(content|composition|loading|masterbatch|amount|fraction|ratio of|"
    r"pass(es)?|recipe|wt\.?%|weight percent|dosage|additive)\b", re.IGNORECASE)


def is_composition(record: dict) -> bool:
    """Is this 'measurement' actually a statement about how the sample was made?"""
    text = f"{record.get('property') or ''} {record.get('property_as_written') or ''}"
    return bool(COMPOSITION_PROPERTY.search(text))


def decide(record: dict, name_ok: dict[str, bool], table_kinds: dict[str, str]) -> tuple[str, str]:
    """Returns (verdict, reason).

    Nothing here asks two sources to agree, which is why it survives papers whose
    prose does not echo their tables — nine of the ten.
    """
    name = str(record.get("sample_id") or "")
    source = str(record.get("found_by") or record.get("source") or "")
    from_table = "tables" in source

    if str(name).strip().lower() in PLACEHOLDERS:
        return REVIEW, "no sample could be attributed to this value"
    if not name_ok.get(name, False):
        return REJECT, f"'{name}' is written nowhere in the paper"

    if from_table:
        kind = table_kinds.get(_table_number(record), RESULTS)
        if kind == REFERENCE:
            return REVIEW, "from a table of literature or data-sheet values, not this paper's measurements"
        if is_composition(record):
            return REVIEW, "this is how the sample was made, not something measured"
        if kind in (RECIPE, MATERIALS_KEY):
            # A measured property sharing a grid with a recipe is still measured.
            return ACCEPT, "a measured value, read from a table, for a sample named in the paper"
        return ACCEPT, "read from a results table, for a sample named in the paper"

    return REVIEW, "found in the prose only — check the value against the paper"


TABLE_NUMBER = re.compile(r"table\s*(\d+)", re.IGNORECASE)


def _table_number(record: dict) -> str:
    for field in ("location", "evidence", "source"):
        found = TABLE_NUMBER.search(str(record.get(field) or ""))
        if found:
            return found.group(1)
    return ""
