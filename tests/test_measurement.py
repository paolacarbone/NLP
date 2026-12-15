"""Parsing printed values into numbers, and rejecting things that are not values.

Every case here came from real output. The rejection tests matter most: a model
asked for a value sometimes returns a fragment of the surrounding sentence, and
such a record survives every later check because its digits do appear in the paper.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from measurement import clean_unit, enrich_all, parse  # noqa: E402


class TestNumbers:
    @pytest.mark.parametrize("raw,number", [
        ("0.43", 0.43),
        ("0,43", 0.43),                 # decimal comma, as printed in European journals
        ("1.34 x 10^5", 134000.0),
        ("1,34 × 10^5", 134000.0),
        ("57 × 10³", 57000.0),          # unicode superscript
        ("-0.5", -0.5),
        ("1000", 1000.0),
    ])
    def test_plain_numbers(self, raw, number):
        assert parse(raw).number == pytest.approx(number)

    @pytest.mark.parametrize("raw,number,uncertainty", [
        ("0,84 ± 0,03", 0.84, 0.03),
        ("16,0 ± 0,2", 16.0, 0.2),
        ("124,5 ± 1,1", 124.5, 1.1),
        ("0.95 +/- 0.01", 0.95, 0.01),
    ])
    def test_uncertainty_is_separated(self, raw, number, uncertainty):
        m = parse(raw)
        assert m.number == pytest.approx(number)
        assert m.uncertainty == pytest.approx(uncertainty)

    @pytest.mark.parametrize("raw,comparator,number", [
        ("> 1000", ">", 1000.0),
        ("<0.5", "<", 0.5),
        ("≥ 12", ">=", 12.0),
        ("≤ 0.5", "<=", 0.5),
        ("~2.5", "~", 2.5),
    ])
    def test_comparators(self, raw, comparator, number):
        m = parse(raw)
        assert (m.comparator, m.number) == (comparator, pytest.approx(number))

    def test_range_keeps_both_ends(self):
        m = parse("0.805-0.812")
        assert (m.low, m.high) == (pytest.approx(0.805), pytest.approx(0.812))
        assert m.number == pytest.approx(0.8085)   # midpoint, for sorting

    def test_negative_number_is_not_read_as_a_range(self):
        assert parse("-0.5").number == pytest.approx(-0.5)
        assert parse("-0.5").low is None


class TestRejection:
    """What must NOT be accepted as a measurement."""

    @pytest.mark.parametrize("raw", [
        "0.5% black masterbatch",           # was stored as a strain hardening modulus
        "0.25% anti-moisture masterbatch",
        "3%wt LDPE",
        "condition b (10% igepal)",
        "not_reported", "not reported", "n/a", "none", "",
    ])
    def test_not_measurements(self, raw):
        m = parse(raw)
        assert not m.is_numeric, f"{raw!r} should have been rejected"
        assert m.problem

    def test_a_bare_percentage_is_still_a_value(self):
        # "0.5" alone is a legitimate measurement even though "0.5% black
        # masterbatch" is not; the difference is the trailing words.
        assert parse("0.5").is_numeric
        assert parse("56,3 ± 1,7").is_numeric

    def test_the_printed_form_is_never_lost(self):
        assert parse("0,84 ± 0,03").raw == "0,84 ± 0,03"
        assert parse("nonsense here").raw == "nonsense here"


class TestUnits:
    @pytest.mark.parametrize("written,canonical", [
        ("[MPa]", "MPa"), ("MPa", "MPa"), ("mpa", "MPa"),
        ("g/cm3", "g/cm³"), ("[g/cm3]", "g/cm³"),
        ("[-]", "dimensionless"), ("-", "dimensionless"),
        ("cm3/10 min", "cm³/10 min"),
        ("°c", "°C"), ("C", "°C"),
        ("not reported", ""), ("n/a", ""),
    ])
    def test_one_spelling_per_unit(self, written, canonical):
        assert clean_unit(written) == canonical

    def test_similar_units_stay_distinct(self):
        # g/10 min and cm3/10 min are different quantities, not spellings.
        assert clean_unit("g/10 min") != clean_unit("cm3/10 min")


def test_enrich_all_reports_what_it_rejected():
    records = [{"value": "0,84 ± 0,03", "unit": "[MPa]"},
               {"value": "0.5% black masterbatch", "unit": "-"},
               {"value": "> 1000", "unit": "h"}]
    summary = enrich_all(records)
    assert summary["numeric"] == 2
    assert summary["not_numeric"] == 1
    assert records[0]["value_number"] == pytest.approx(0.84)
    assert records[0]["unit"] == "MPa"          # tidied in place
    assert records[2]["value_comparator"] == ">"
    assert "masterbatch" in summary["problems"][0]["value"]
