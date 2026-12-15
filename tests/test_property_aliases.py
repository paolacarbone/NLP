"""One quantity, many names.

The cases here are the ones raised in review: a paper prints "⟨Gp⟩" in its table
and "strain hardening modulus" in its text, and two extractions of the same value
looked like two different findings.

The tests that matter most are the ones asserting what is NOT normalised. It would
be easy to make this module guess more often; a wrong guess silently merges two
different quantities, which is worse than leaving a name alone.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from property_aliases import (  # noqa: E402
    build_paper_map, normalise, strip_condition, strip_unit, unknown_properties)


class TestNormalisation:
    @pytest.mark.parametrize("written", [
        "<Gp>", "⟨Gp⟩", "G_p", "SHM", "strain hardening modulus",
        "strain hardening modulus <Gp>", "< Gp > 23 °C", "<Gp> 80 °C [MPa]",
    ])
    def test_all_the_forms_of_one_quantity_agree(self, written):
        assert normalise(written) == "strain hardening modulus"

    @pytest.mark.parametrize("written,canonical", [
        ("SIS ratio", "stepwise isothermal segregation ratio"),
        ("NDR", "natural draw ratio"),
        ("ESCR", "environmental stress cracking resistance"),
        ("MFI", "melt flow rate"), ("MFR", "melt flow rate"),
        ("MVR", "melt volume rate"),
        ("PDI", "molecular weight distribution"),
        ("Mw", "weight average molecular weight"),
        ("Charpy", "charpy impact strength"),
    ])
    def test_common_abbreviations(self, written, canonical):
        assert normalise(written) == canonical

    def test_the_false_duplicate_from_review_is_resolved(self):
        a, b = "< Gp > 23 °C", "strain hardening modulus <Gp>"
        assert normalise(a) == normalise(b)


class TestRestraint:
    """Where the module must refuse to guess."""

    @pytest.mark.parametrize("name", [
        "tie molecule density",        # NOT density
        "cross-link density",          # NOT density
        "entanglement molecular weight",
        "damping function",
        "Rouse relaxation time",
    ])
    def test_unknown_quantities_are_left_alone(self, name):
        assert normalise(name) == name

    def test_ambiguous_shorthand_is_not_resolved(self):
        # "A" and "a" fold together, and in polymer science they are genuinely
        # different quantities. Neither may win.
        paper = build_paper_map([
            {"name": "tie molecule density", "abbreviations": ["A"]},
            {"name": "Mark-Houwink coefficient", "abbreviations": ["a", "K"]}])
        assert normalise("A", paper) == "A"        # unresolved, on purpose
        assert normalise("K", paper) == "Mark-Houwink coefficient"   # unambiguous

    def test_unknown_properties_are_reported_for_a_human(self):
        found = unknown_properties(["<Gp>", "damping function", "MFR", "tie molecule density"])
        assert "damping function" in found
        assert "tie molecule density" in found
        assert "<Gp>" not in found


class TestPaperOwnDefinitions:
    def test_a_papers_own_abbreviations_win(self):
        paper = build_paper_map([{"name": "tie molecule density", "abbreviations": ["A"]}])
        assert normalise("A", paper) == "tie molecule density"
        assert normalise("A") == "A"        # without the paper's help, no guess

    def test_single_letters_survive(self):
        # Papers label resins "A" and "B"; a filler-word filter must not eat them.
        paper = build_paper_map([{"name": "tie molecule concentration",
                                  "abbreviations": ["A", "f"]}])
        assert normalise("A", paper) == "tie molecule concentration"
        assert normalise("f", paper) == "tie molecule concentration"

    def test_a_papers_full_name_is_itself_normalised(self):
        # "branching factor" is a known alias of "branching index", so a paper
        # declaring it should still land on the project-wide canonical name.
        paper = build_paper_map([{"name": "branching factor", "abbreviations": ["g"]}])
        assert normalise("g", paper) == "branching index"


class TestConditionsAndUnits:
    @pytest.mark.parametrize("written,name,condition", [
        ("< Gp > 23 °C", "< Gp >", "23 °C"),
        ("NDR 80 °C", "NDR", "80 °C"),
        ("MFR (5 kg)", "MFR", "5 kg"),
        ("density", "density", ""),
    ])
    def test_a_condition_glued_to_the_name_is_separated(self, written, name, condition):
        got_name, got_condition = strip_condition(written)
        assert got_name == name
        assert got_condition == condition

    @pytest.mark.parametrize("written,expected", [
        ("<Gp> 80 °C [MPa]", "<Gp> 80 °C"),
        ("Low temperature melting peak [°C]", "Low temperature melting peak"),
        ("NDR 23 °C [-]", "NDR 23 °C"),
        ("density [g/cm3]", "density"),
    ])
    def test_units_in_the_heading_are_removed(self, written, expected):
        assert strip_unit(written) == expected

    def test_a_real_qualifier_is_not_mistaken_for_a_unit(self):
        assert strip_unit("crystallinity (second heating scan)") == \
            "crystallinity (second heating scan)"
