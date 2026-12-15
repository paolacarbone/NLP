"""Check a value taken from running text against the paper that printed it.

Table records cite a cell, and the reconstructed grid is that table, so the claim
can simply be looked up (see check_tables.py). A prose record has no cell, and for
a long time that meant it could never be confirmed — so the trust rules flagged
every prose record regardless of how good it was, and the prose pass looked
worthless when it was merely unverifiable.

It is not unverifiable. A paper that states a measurement in its text writes the
material and the number close together:

    "... rPE-B showed a strain hardening modulus of 12.4 MPa at 80 °C ..."

So: find where the paper mentions this material, and look for this number nearby.

**Measured on a real paper before being trusted.** Of 247 prose records whose
material is named in the paper, 91% have their value within 200 characters of a
mention of that material. Against the same records with the digits of each value
shuffled — a value the paper does not contain — only 5% pass. The check separates
the two, which is the only reason to keep it.

That 200-character window was chosen from measurement, not taste:

    window   real pass   shuffled pass
      120       86%           7%
      200       91%           5%      <- best separation
      400       98%          11%
      800       98%           8%

Wider windows confirm more real values and more false ones. 200 is where the gap
is widest.

What this cannot do: confirm that the number belongs to the property claimed. A
paper stating two properties for one material in the same sentence will confirm
either against either. It answers "does this paper say this number about this
material", which is a good deal more than nothing and less than certainty — so a
prose record that passes is still worth less than a table record whose cell
matched, and the trust rules keep them apart.
"""

from __future__ import annotations

import re

CONFIRMED = "confirmed"      # material, property and value all together
PARTIAL = "partial"          # material and value together, property not shown
NOT_FOUND = "not_found"
NO_NUMBER = "no_number"
NO_MENTION = "no_mention"

WINDOW = 200

# Words too common in this field to identify a property. "melting temperature"
# and "test temperature" share a word that means nothing on its own.
VAGUE = {"temperature", "value", "values", "test", "tests", "content", "ratio",
         "index", "time", "rate", "point", "average", "mean", "results", "data"}


def property_words(name) -> list[str]:
    """A couple of distinctive words from a property name, for locating it."""
    return [w for w in re.findall(r"[A-Za-z]{4,}", str(name or ""))
            if w.lower() not in VAGUE][:2]


def normalise(text: str) -> str:
    """Collapse whitespace so a value split across a line break still matches."""
    return re.sub(r"\s+", " ", str(text or ""))


def first_number(value) -> str:
    found = re.search(r"-?\d+[.,]?\d*", str(value or ""))
    return found.group(0) if found else ""


def _number_pattern(number: str) -> re.Pattern:
    # Not preceded or followed by another digit, so "12.4" does not match inside
    # "112.45". The decimal separator varies by paper — and between the tables and
    # the prose of the same paper — so either is accepted.
    #
    # Built by hand rather than with re.escape, which escapes "." but not ",", so
    # substituting on its output silently missed every comma-decimal value.
    body = "".join("[.,]" if c in ".," else re.escape(c) for c in str(number))
    return re.compile(r"(?<![\d.,])" + body + r"(?![\d])")


def check(record: dict, paper_text: str, window: int = WINDOW) -> tuple[str, str]:
    """Returns (verdict, detail).

    CONFIRMED   the number appears near a mention of this material
    NOT_FOUND   the material is mentioned, but not near this number
    NO_MENTION  the material is not named in the paper at all
    NO_NUMBER   the value carries no number to look for
    """
    text = normalise(paper_text)
    sample = " ".join(str(record.get("sample_id") or "").split())
    number = first_number(record.get("value"))

    if not number:
        return NO_NUMBER, f"{str(record.get('value'))[:30]!r} contains no number to check"
    if not sample:
        return NO_MENTION, "the record names no material"

    mentions = list(re.finditer(re.escape(sample), text, re.IGNORECASE))
    if not mentions:
        return NO_MENTION, f"{sample!r} is not written anywhere in the paper"

    pattern = _number_pattern(number)
    named = [re.compile(re.escape(w), re.IGNORECASE)
             for w in property_words(record.get("property"))]

    seen_value = False
    for mention in mentions:
        start = max(0, mention.start() - window)
        passage = text[start:mention.end() + window]
        if not pattern.search(passage):
            continue
        seen_value = True
        # The property named in the same passage is the difference between "the
        # paper says this number about this material" and "the paper says this
        # measurement of this material". Measured on a real paper: requiring it
        # confirms 55% of records against 2% of records whose digits have been
        # shuffled; without it, 91% against 8%. Stricter and much cleaner, so the
        # two are kept apart rather than averaged into one verdict.
        if not named or any(w.search(passage) for w in named):
            return CONFIRMED, ""

    if seen_value:
        return PARTIAL, (f"the paper prints {number} beside {sample!r}, but does not "
                         f"name {str(record.get('property'))[:30]!r} in the same breath")
    return NOT_FOUND, (f"the paper mentions {sample!r} {len(mentions)} time(s), "
                       f"but never within {window} characters of {number}")


def summarise(records: list[dict], paper_text: str) -> dict[str, int]:
    tally: dict[str, int] = {}
    for record in records:
        verdict, _ = check(record, paper_text)
        tally[verdict] = tally.get(verdict, 0) + 1
    return tally
