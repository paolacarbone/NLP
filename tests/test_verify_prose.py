"""Checking a value taken from running text against the paper that printed it.

A table record cites a cell and the rebuilt grid is that table, so the claim can
be looked up. A prose record has no cell — and because nothing could confirm it,
the trust rules flagged every prose record regardless of quality. The text pass
looked worthless when it was only unchecked.

It is checkable: a paper stating a measurement writes the material and the number
close together. These tests fix the behaviour that measurement settled on.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))

import verify_prose as V  # noqa: E402

PAPER = (
    "The recyclates were characterised in detail. rPE-B showed a strain hardening "
    "modulus of 12.4 MPa at 80 C, markedly below the virgin grade. For rPE-A the "
    "melt flow rate was 0.34 g/10 min. Charpy notched impact strength is discussed "
    "in Section 4. A separate series, vPE-1, reached 977 MPa tensile modulus."
)


def record(sample, value, prop=""):
    return {"sample_id": sample, "value": value, "property": prop}


class TestWhatCounts:
    def test_material_property_and_value_together_is_confirmed(self):
        verdict, _ = V.check(record("rPE-B", "12.4", "strain hardening modulus"), PAPER)
        assert verdict == V.CONFIRMED

    def test_material_and_value_without_the_property_is_only_partial(self):
        """"the paper says this number about this material" is weaker than "the
        paper says this measurement of this material", and the difference is worth
        keeping: requiring the property confirms 55% of real records against 2% of
        records whose digits were shuffled, where dropping it gives 91% against 8%."""
        verdict, why = V.check(record("rPE-B", "12.4", "crystallinity"), PAPER)
        assert verdict == V.PARTIAL
        assert "crystallinity" in why

    def test_a_value_the_paper_does_not_print_is_not_found(self):
        verdict, _ = V.check(record("rPE-B", "99.9", "strain hardening modulus"), PAPER)
        assert verdict == V.NOT_FOUND

    def test_a_material_the_paper_never_mentions(self):
        verdict, why = V.check(record("rPE-Z", "12.4", "density"), PAPER)
        assert verdict == V.NO_MENTION and "not written anywhere" in why

    def test_a_value_with_no_number_cannot_be_checked(self):
        verdict, _ = V.check(record("rPE-B", "not reported", "density"), PAPER)
        assert verdict == V.NO_NUMBER


class TestNotFooledEasily:
    def test_a_number_far_from_its_material_does_not_confirm(self):
        """977 belongs to vPE-1, at the other end of the passage."""
        verdict, _ = V.check(record("rPE-B", "977", "tensile modulus"), PAPER)
        assert verdict in (V.NOT_FOUND, V.PARTIAL)

    def test_a_number_inside_a_longer_one_does_not_match(self):
        """"12.4" must not match inside "112.45" — that would confirm values the
        paper never printed."""
        text = "Sample A gave 112.45 MPa."
        verdict, _ = V.check(record("Sample A", "12.4", "modulus"), text)
        assert verdict == V.NOT_FOUND

    def test_a_decimal_comma_still_matches(self):
        """Papers in this corpus print both "12.4" and "12,4"."""
        verdict, _ = V.check(record("rPE-B", "12,4", "strain hardening modulus"), PAPER)
        assert verdict == V.CONFIRMED

    def test_a_value_split_across_a_line_break_still_matches(self):
        text = "rPE-B showed a strain hardening\nmodulus of 12.4 MPa."
        verdict, _ = V.check(record("rPE-B", "12.4", "strain hardening modulus"), text)
        assert verdict == V.CONFIRMED


class TestLocatingTheProperty:
    @pytest.mark.parametrize("name,expected", [
        ("strain hardening modulus", ["strain", "hardening"]),
        ("melt flow rate", ["melt", "flow"]),
        # Words shared by half the properties in the field identify nothing:
        # "melting temperature" and "test temperature" would match each other.
        ("melting temperature", ["melting"]),
        ("test value", []),
    ])
    def test_only_distinctive_words_are_used(self, name, expected):
        assert V.property_words(name) == expected

    def test_a_property_with_no_usable_words_falls_back_to_the_value(self):
        """With nothing distinctive to look for, the value near the material is
        the best available evidence — better than refusing to check at all."""
        verdict, _ = V.check(record("rPE-A", "0.34", "rate"), PAPER)
        assert verdict == V.CONFIRMED
