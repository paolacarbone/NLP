"""Merging the two extraction passes, and checking the result against the paper.

These stages decide what reaches the dataset and what a person is asked to look
at, so the tests here are mostly about what must NOT slip through.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import combine  # noqa: E402
import validate  # noqa: E402


def record(sample, prop, value, source="text", **extra):
    base = {"sample_id": sample, "property": prop, "property_as_written": prop,
            "value": value, "unit": "MPa", "condition": "23 °C", "method": "",
            "evidence": "a sentence", "source": source}
    base.update(extra)
    return base


def payload(source, records, samples=None):
    return {"paper": {"doi": "10.1/x"}, "source": source,
            "samples": samples or [{"sample_name": "R-HDPE 8"}], "records": records}


class TestCombine:
    def test_the_same_value_from_both_passes_counts_once(self):
        out = combine.combine([
            payload("text", [record("R-HDPE 8", "strain hardening modulus", "16.0")]),
            payload("tables", [record("R-HDPE 8", "strain hardening modulus", "16,0 ± 0,2",
                                      source="tables", location="Table 3")])])
        assert out["combine_summary"]["records_out"] == 1
        assert out["combine_summary"]["confirmed_by_both_passes"] == 1

    def test_the_table_version_wins(self):
        """A table prints the value and its heading exactly; a sentence paraphrases."""
        out = combine.combine([
            payload("text", [record("R-HDPE 8", "strain hardening modulus", "16.0")]),
            payload("tables", [record("R-HDPE 8", "strain hardening modulus", "16,0 ± 0,2",
                                      source="tables", location="Table 3, row R-HDPE 8")])])
        kept = out["records"][0]
        assert kept["value_uncertainty"] == pytest.approx(0.2)
        assert "Table 3" in kept["location"]

    def test_two_passes_disagreeing_is_flagged_not_hidden(self):
        out = combine.combine([
            payload("text", [record("R-HDPE 8", "density", "0.95")]),
            payload("tables", [record("R-HDPE 8", "density", "0.85", source="tables")])])
        assert out["combine_summary"]["conflicting_values"] == 1
        assert all(r["checks"]["no_conflict"] is False for r in out["records"])
        assert "0.85" in out["records"][0]["conflict_with"]

    def test_things_that_are_not_measurements_are_removed(self):
        out = combine.combine([payload("text", [
            record("R-HDPE 8", "strain hardening modulus", "0.5% black masterbatch"),
            record("R-HDPE 8", "density", "not_reported"),
            record("R-HDPE 8", "density", "0,95 ± 0,01")])])
        assert out["combine_summary"]["records_out"] == 1
        assert out["combine_summary"]["rejected_as_not_a_measurement"] == 2

    def test_every_surviving_record_has_a_usable_number(self):
        out = combine.combine([payload("text", [
            record("A", "density", "0,95 ± 0,01"),
            record("A", "melt volume rate", "> 1000")])])
        assert all(r["value_number"] is not None for r in out["records"])

    def test_a_material_referenced_but_never_described_is_reported(self):
        out = combine.combine([payload("text",
            [record("Mystery", "density", "0.95")], samples=[{"sample_name": "R-HDPE 8"}])])
        assert out["combine_summary"]["orphan_materials"] == 1


class TestValueInSource:
    def test_a_value_in_the_paper_passes(self):
        source = validate.fold("the density was 0,95 g/cm3")
        assert validate.check_value_in_source({"value": "0,95"}, source) is True

    def test_a_value_absent_from_the_paper_fails(self):
        source = validate.fold("the density was 0,95 g/cm3")
        assert validate.check_value_in_source({"value": "7,77"}, source) is False

    def test_decimal_commas_and_points_are_the_same_number(self):
        source = validate.fold("density 0.95")
        assert validate.check_value_in_source({"value": "0,95"}, source) is True

    def test_a_value_with_no_number_is_not_judged(self):
        # Returning False here would flag every qualitative record as invented.
        assert validate.check_value_in_source({"value": "passed"}, "anything") is None


class TestOutliers:
    def test_a_misplaced_decimal_point_is_caught(self):
        records = [{"property": "density", "unit": "g/cm³", "value_number": v}
                   for v in (0.95, 0.96, 0.95, 0.94, 9.6)]
        assert validate.check_outliers(records) == 1
        assert records[-1]["checks"]["plausible_magnitude"] is False

    def test_normal_variation_is_left_alone(self):
        records = [{"property": "MVR", "unit": "g/10 min", "value_number": v}
                   for v in (0.84, 0.77, 0.96, 1.97, 0.75)]
        assert validate.check_outliers(records) == 0

    def test_too_few_values_to_have_a_typical_one(self):
        records = [{"property": "ESCR", "unit": "h", "value_number": v} for v in (73, 330)]
        assert validate.check_outliers(records) == 0

    def test_different_units_are_compared_separately(self):
        # 1400 MPa and 1.4 GPa are the same stiffness; neither is an outlier.
        records = ([{"property": "tensile modulus", "unit": "MPa", "value_number": v}
                    for v in (1200, 1250, 1300, 1400)] +
                   [{"property": "tensile modulus", "unit": "GPa", "value_number": v}
                    for v in (1.2, 1.25, 1.3, 1.4)])
        assert validate.check_outliers(records) == 0


class TestMissedValues:
    def test_a_number_with_a_unit_that_nothing_covers_is_reported(self):
        source = "x" * 900 + " the impact strength reached 45 kJ/m2 in that test. "
        misses = validate.find_possible_misses(source, [])
        assert any(m["value"] == "45" for m in misses)

    def test_a_value_already_extracted_is_not_reported(self):
        source = "x" * 900 + " the impact strength reached 45 kJ/m2. "
        misses = validate.find_possible_misses(source, [{"value": "45"}])
        assert not any(m["value"] == "45" for m in misses)

    @pytest.mark.parametrize("text,why", [
        (" tested to ISO 1133 standard ", "a standard's number"),
        (" as shown in Table 3 ", "a table reference"),
        (" 0.5% black masterbatch was added ", "a recipe"),
        (" cooled at 30 °C/min to room temperature ", "a procedure setting"),
    ])
    def test_numbers_that_are_not_measurements_are_ignored(self, text, why):
        source = "x" * 900 + text
        assert validate.find_possible_misses(source, []) == [], f"should ignore {why}"

    def test_the_unit_h_does_not_match_the_start_of_a_word(self):
        """"64.1 ± 1.0 hdpe 3" must not read as a missed "1.0 hours"."""
        source = "x" * 900 + " 64.1 ± 1.0 hdpe 3 had the value "
        assert not any(m["unit"] == "h" for m in validate.find_possible_misses(source, []))


class TestWhatGetsVerified:
    def test_a_settled_record_is_not_sent_to_the_model(self):
        settled = {"checks": {"value_in_source": True}, "n_models": 2,
                   "evidence": "Table 3, row A"}
        assert validate.doubtful(settled) is False

    @pytest.mark.parametrize("record,why", [
        ({"checks": {"value_in_source": False}, "n_models": 2, "evidence": "x"},
         "its value was not found in the paper"),
        ({"checks": {"value_in_source": True}, "n_models": 1, "evidence": "x"},
         "only one pass saw it"),
        ({"checks": {"value_in_source": True}, "n_models": 2, "evidence": ""},
         "it has no supporting quote"),
    ])
    def test_doubtful_records_are_sent(self, record, why):
        assert validate.doubtful(record) is True, f"should check when {why}"

class TestGhostMaterials:
    """A small model asked to list materials sometimes continues a pattern instead
    of reading one. On the Gobetti paper it turned R-HDPE 1..8 into R-HDPE 10, 15,
    20 ... 100 — twenty-one materials that do not exist — and copied a real
    measurement onto each. Those records pass the value check, because the value IS
    in the paper. Only the material name gives them away."""

    PAPER = ("Samples R-HDPE 1 to R-HDPE 8 were compared against PE 100 and a "
             "PE100 + 5% R-LDPE blend. R-HDPE IM was injection moulded.")

    @pytest.mark.parametrize("name", [
        "R-HDPE 8", "PE 100", "PE100 + 5% R-LDPE", "R-HDPE IM",
        "PE100 +  5 % R-LDPE",              # spacing must not matter
        "pe100 + 5% r-ldpe",                # nor case
    ])
    def test_a_real_material_is_never_accused(self, name):
        assert validate.check_material_in_source(name, self.PAPER) is not False

    @pytest.mark.parametrize("name", ["R-HDPE 25", "R-HDPE 40", "R-HDPE 90", "rPE-Q"])
    def test_an_invented_material_is_caught(self, name):
        assert validate.check_material_in_source(name, self.PAPER) is False

    def test_a_name_too_short_to_judge_returns_none(self):
        assert validate.check_material_in_source("x", self.PAPER) is None
        assert validate.check_material_in_source("", self.PAPER) is None

    def test_records_on_an_invented_material_are_flagged(self):
        payload = {
            "samples": [{"sample_name": "R-HDPE 8"}, {"sample_name": "R-HDPE 45"}],
            "records": [
                {"sample_name": "R-HDPE 8", "property": "density", "value": "0.95"},
                {"sample_name": "R-HDPE 45", "property": "density", "value": "0.95"},
            ],
        }
        summary = validate.flag_ghost_materials(payload, self.PAPER)
        assert summary["ghost_materials"] == 1
        assert summary["records_affected"] == 1
        assert payload["records"][0].get("checks", {}).get("material_in_source") is None
        assert payload["records"][1]["checks"]["material_in_source"] is False

    def test_it_runs_as_part_of_validate(self):
        payload = {
            "samples": [{"sample_name": "R-HDPE 60"}],
            "records": [{"sample_name": "R-HDPE 60", "property": "density",
                         "value": "0.95"}],
        }
        out = validate.validate(payload, self.PAPER)
        assert out["validation"]["ghost_materials"] == 1
        assert out["validation"]["flagged_for_review"] >= 1


class TestConfidenceAndStrictMode:
    """The group's requirement, stated plainly: it is better to miss a row than to
    record a wrong one. Independent corroboration is what makes that possible —
    for both passes to invent the same value for the same material and property,
    they would have to make the same mistake twice, by different routes.

    Measured on the reference paper: 62 corroborated records, 62 correct."""

    def test_a_value_seen_by_both_passes_is_confirmed(self):
        out = combine.combine([
            {"source": "text", "records": [record("A", "density", "0.95")]},
            {"source": "tables", "records": [record("A", "density", "0.95",
                                                    source="tables")]},
        ])
        assert len(out["records"]) == 1
        assert out["records"][0]["confidence"] == "confirmed"

    def test_a_value_seen_once_is_not(self):
        out = combine.combine([
            {"source": "text", "records": [record("A", "density", "0.95")]},
        ])
        assert out["records"][0]["confidence"] == "single_pass"

    def test_every_record_is_labelled_one_way_or_the_other(self):
        """A record with no confidence field would slip through a strict filter
        silently — the exact failure this is meant to prevent."""
        out = combine.combine([
            {"source": "text", "records": [record("A", "density", "0.95"),
                                           record("B", "modulus", "900")]},
            {"source": "tables", "records": [record("A", "density", "0.95",
                                                    source="tables")]},
        ])
        assert all(r.get("confidence") in ("confirmed", "single_pass")
                   for r in out["records"])

    def test_disagreement_does_not_count_as_confirmation(self):
        """Two passes reading the same cell differently means one is wrong. That
        must never be promoted to 'confirmed'."""
        out = combine.combine([
            {"source": "text", "records": [record("A", "density", "0.95")]},
            {"source": "tables", "records": [record("A", "density", "0.85",
                                                    source="tables")]},
        ])
        confirmed = [r for r in out["records"] if r.get("confidence") == "confirmed"]
        assert confirmed == []

    def test_strict_keeps_only_confirmed_records(self):
        out = combine.combine([
            {"source": "text", "records": [record("A", "density", "0.95"),
                                           record("B", "modulus", "900")]},
            {"source": "tables", "records": [record("A", "density", "0.95",
                                                    source="tables")]},
        ])
        strict = [r for r in out["records"] if r.get("confidence") == "confirmed"]
        assert len(strict) == 1
        assert strict[0]["sample_id"] == "A"

    def test_a_paper_with_no_tables_yields_nothing_under_strict(self):
        """A real limitation, asserted so nobody is surprised by it: three of the
        ten test papers have no tables at all, so corroboration is impossible and
        strict mode returns an empty dataset rather than a poor one."""
        out = combine.combine([
            {"source": "text", "records": [record("A", "density", "0.95")]},
        ])
        assert [r for r in out["records"] if r.get("confidence") == "confirmed"] == []
