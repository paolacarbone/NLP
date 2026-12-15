"""Turning what a paper prints into something you can actually compute with.

The point of the dataset is to compare properties across papers and to predict
them. Neither is possible while a measurement is the string "0,84 ± 0,03": you
cannot sort it, plot it, average it, or feed it to anything. So every value is
parsed into its parts and stored alongside the original text:

    "0,84 ± 0,03"   ->  number 0.84, uncertainty 0.03
    "> 1000"        ->  number 1000, comparator ">"
    "1.34 x 10^5"   ->  number 134000.0
    "0.805-0.812"   ->  number 0.8085, range 0.805 to 0.812

The printed form is never discarded — it is what the paper says, and the parsed
number is only an interpretation of it.

This module also decides what is NOT a measurement. A model asked for a value will
sometimes return a fragment of the surrounding sentence; "0.5% black masterbatch"
appeared in our own output as a strain hardening modulus, and passed the
value-in-source check because "0.5" occurs somewhere in the paper. Rejecting these
at the door matters more than any downstream check.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Scientific notation in the many forms papers use.
SCI = re.compile(r"^([-+]?\d+(?:[.,]\d+)?)\s*(?:x|×|\*)\s*10\s*\^?\s*([-+]?\d+)$", re.IGNORECASE)
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")

# Words that mean the value is a piece of prose, not a measurement.
NOT_A_VALUE = re.compile(
    r"[a-z]{4,}", re.IGNORECASE)          # any real word suggests a sentence fragment
ALLOWED_WORDS = {
    "not_reported", "not reported", "n/a", "na", "none", "nil",
    "passed", "failed", "pass", "fail", "yes", "no",
}

# A number followed by its unit, as prose writes it: "200 K", "12.4 MPa",
# "0,96 g/cm3", "23 kJ/m2", "300 ps". The unit is short by construction — a long
# run of letters is caught earlier as a sentence fragment — and may contain the
# slash, digits and superscripts that unit symbols use.
UNIT_AFTER_NUMBER = re.compile(
    r"^([-+]?\d+(?:[.,]\d+)?)\s*"
    r"[A-Za-zµμΩ°/·%·^⁻⁰¹²³⁴⁵⁶⁷⁸⁹0-9.\-]{1,14}$")


@dataclass
class Measurement:
    """One value, parsed. `raw` is always what the paper printed."""

    raw: str
    number: float | None = None
    uncertainty: float | None = None
    comparator: str = ""            # ">", "<", ">=", "<=", "~"
    low: float | None = None        # for a range
    high: float | None = None
    # A footnote marker printed against the value: the "a" in "0.34a". Kept rather
    # than discarded because in at least one paper it is what separates a value the
    # authors measured from one quoted off a supplier's data sheet — the provenance
    # question the trust rules exist to answer.
    footnote: str = ""
    is_numeric: bool = False
    problem: str = ""               # why it could not be parsed, if it could not

    def as_dict(self) -> dict:
        return {
            "value": self.raw,
            "value_number": self.number,
            "value_uncertainty": self.uncertainty,
            "value_comparator": self.comparator,
            "value_low": self.low,
            "value_high": self.high,
            "value_is_numeric": self.is_numeric,
            "value_problem": self.problem,
            "value_footnote": self.footnote,
        }


def _to_float(text: str) -> float | None:
    """A number, tolerating decimal commas and scientific notation."""
    text = text.strip().translate(SUPERSCRIPT)
    match = SCI.match(text)
    if match:
        try:
            return float(match.group(1).replace(",", ".")) * (10 ** int(match.group(2)))
        except ValueError:
            return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def parse(raw: str) -> Measurement:
    """Parse a printed value. Never raises; unparseable input is reported, not lost."""
    original = str(raw or "").strip()
    m = Measurement(raw=original)
    if not original:
        m.problem = "empty"
        return m

    text = unicodedata.normalize("NFKC", original)
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text).strip()

    lowered = text.lower().strip(" .")
    if lowered in ALLOWED_WORDS:
        m.problem = "not a measurement"
        return m

    # A value containing an actual word is almost always a fragment of a sentence
    # that has been mistaken for a number.
    stripped_units = re.sub(r"(?:wt|mol|vol)?\s*%|°\s*[cf]|\bkg\b|\bg\b|\bh\b|\bmin\b|\bs\b",
                            " ", text, flags=re.IGNORECASE)
    if NOT_A_VALUE.search(stripped_units):
        m.problem = f"looks like text, not a measurement: {original[:40]!r}"
        return m

    # A footnote marker glued to the number: "0.34a", ">20b", "0.53b". Tables mark
    # provenance this way — in the Karaagac paper "a" means the authors measured it
    # and "b" means it came from a data sheet. The letter has to come off before
    # the number can be read, and it dropped every value in that table: all twenty
    # records were rejected as "not a measurement", so the paper loaded with none.
    #
    # Only a single letter directly against a digit, so "0.34a" is stripped while
    # "0.34 abs" stays a word and is still refused.
    footnote = re.search(r"(?<=\d)([a-z])\s*$", text)
    if footnote:
        m.footnote = footnote.group(1)
        text = text[:footnote.start()].strip()

    # Leading comparator: "> 1000", "≤ 0.5"
    comparator = re.match(r"^\s*(>=|<=|≥|≤|>|<|~|≈|ca\.?)\s*", text)
    if comparator:
        symbol = comparator.group(1)
        m.comparator = {"≥": ">=", "≤": "<=", "≈": "~", "ca": "~", "ca.": "~"}.get(symbol, symbol)
        text = text[comparator.end():].strip()

    # Uncertainty: "0,84 ± 0,03"
    parts = re.split(r"\s*(?:±|\+/-|\+-)\s*", text)
    if len(parts) == 2:
        value, uncertainty = _to_float(parts[0]), _to_float(parts[1])
        if value is not None:
            m.number, m.uncertainty, m.is_numeric = value, uncertainty, True
            return m

    # A range: "0.805-0.812" (but not a negative number)
    range_match = re.match(r"^([-+]?\d+(?:[.,]\d+)?)\s*(?:-|to|–)\s*([-+]?\d+(?:[.,]\d+)?)$", text)
    if range_match:
        low, high = _to_float(range_match.group(1)), _to_float(range_match.group(2))
        if low is not None and high is not None and high >= low:
            m.low, m.high, m.number, m.is_numeric = low, high, (low + high) / 2, True
            return m

    value = _to_float(text)
    if value is not None:
        m.number, m.is_numeric = value, True
        return m

    # A number with its unit written next to it: "200 K", "12.4 MPa", "0,96 g/cm3".
    # Prose states values this way constantly — the unit is part of the sentence,
    # not a separate column — and every one of them was being discarded as "not a
    # measurement". On a paper whose result is a glass transition temperature, that
    # threw away 93 records carrying the paper's headline finding.
    #
    # It hid in this corpus because the unit-stripping above covers %, °C, kg, g, h,
    # min and s, which is most of what experimental HDPE papers print. Kelvin,
    # MPa, g/cm3, kJ/m2, nm and ps are not in that list.
    #
    # The unit is captured separately on the record, so it is not lost by being
    # dropped here. The 4-or-more-letter test above still rejects prose: "increases
    # steadily" does not reach this line.
    tail = UNIT_AFTER_NUMBER.match(text)
    if tail:
        value = _to_float(tail.group(1))
        if value is not None:
            m.number, m.is_numeric = value, True
            return m

    m.problem = f"could not be read as a number: {original[:40]!r}"
    return m


# --- units ----------------------------------------------------------------

# Written form -> the form used in the dataset. Keeps "g/10 min" and
# "cm3/10 min" apart, because they are genuinely different quantities.
UNIT_CANONICAL = {
    "": "", "-": "dimensionless", "[-]": "dimensionless", "dimensionless": "dimensionless",
    "none": "dimensionless", "no unit": "dimensionless",
    "g/cm3": "g/cm³", "g/cm³": "g/cm³", "g cm-3": "g/cm³", "kg/m3": "kg/m³",
    "g/10min": "g/10 min", "g/10 min": "g/10 min",
    "cm3/10min": "cm³/10 min", "cm3/10 min": "cm³/10 min", "cm³/10 min": "cm³/10 min",
    "mpa": "MPa", "gpa": "GPa", "kpa": "kPa", "pa": "Pa", "pa.s": "Pa·s", "pa·s": "Pa·s",
    "kj/m2": "kJ/m²", "kj/m²": "kJ/m²", "j/g": "J/g",
    "c": "°C", "°c": "°C", "degc": "°C", "k": "K",
    "%": "%", "wt%": "wt%", "wt.%": "wt%", "wt %": "wt%", "m%": "m%",
    "h": "h", "hours": "h", "hour": "h", "min": "min", "s": "s",
    "g/mol": "g/mol", "ml/g": "mL/g", "kg": "kg", "mm": "mm",
    "not_reported": "", "not reported": "", "n/a": "",
}


def clean_unit(unit: str) -> str:
    """One spelling per unit. '[MPa]' and 'MPa' are the same thing."""
    text = str(unit or "").strip().strip("[]() ")
    text = unicodedata.normalize("NFKC", text)
    key = re.sub(r"\s+", " ", text).lower()
    if key in UNIT_CANONICAL:
        return UNIT_CANONICAL[key]
    key2 = key.replace(" ", "")
    return UNIT_CANONICAL.get(key2, text)


def enrich(record: dict) -> dict:
    """Add the parsed fields to a record, in place."""
    parsed = parse(record.get("value", ""))
    record.update(parsed.as_dict())
    record["unit"] = clean_unit(record.get("unit", ""))
    return record


def enrich_all(records: list[dict]) -> dict:
    """Parse every record and report what could not be read."""
    numeric = rejected = 0
    problems: list[dict] = []
    for record in records:
        enrich(record)
        if record["value_is_numeric"]:
            numeric += 1
        else:
            rejected += 1
            problems.append({"sample": record.get("sample_id"),
                             "property": record.get("property"),
                             "value": record.get("value"),
                             "why": record.get("value_problem")})
    return {"numeric": numeric, "not_numeric": rejected, "problems": problems}
