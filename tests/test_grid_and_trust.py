"""Column reconstruction, and the rules that decide what to keep.

Both of these replaced something that failed on real papers, and each test below
names the failure it guards against. Run against the actual PDFs in the corpus —
no fixtures — because the faults were all in reading real page layouts, and a
synthetic table would not have caught any of them.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "pipeline"))

import roster                                   # noqa: E402
import trust                                    # noqa: E402
from backend import pdf_tables                  # noqa: E402

PDFS = ROOT / "corpus" / "test_pdfs"
GOBETTI = PDFS / ("Application of short-term methods to estimate the environmental "
                  "stress cracking resistance of recycled HDPE.pdf")
ASSESSMENT = PDFS / ("Assessment of Commercially Available Polyethylene Recyclates for "
                     "Blow Molding Applications by a Novel Environmental Stress Cracking "
                     "Method.pdf")
KARAAGAC = PDFS / ("The effect of PP contamination in recycled high-density polyethylene "
                   "(rPE-HD) from post-consumer bottle waste and their compatibilization "
                   "with olefin block copolymer (OBC).pdf")
PIPES = PDFS / ("Short- and Long-Term Performance of Pipe Compounds Containing "
                "Polyethylene Post-Consumer Recyclates from Packaging Waste.pdf")

# Guard on a PDF, not on the folder. corpus/test_pdfs/ is committed — it holds
# DOWNLOAD_THESE.md — so the folder always exists and this skip never fired. On a
# clean clone, where the papers themselves cannot be redistributed, these 14 tests
# ran against absent files and failed, which is the first thing anyone cloning the
# repository would have seen. The sibling guard in test_pipeline_runs.py checks a
# file and has always been right.
pytestmark = pytest.mark.skipif(
    not ASSESSMENT.exists(), reason="corpus PDFs not present (see corpus/test_pdfs/DOWNLOAD_THESE.md)")


def table(pdf: Path, number: str):
    for region in pdf_tables.find_tables(pdf):
        if region.number == number:
            return region
    raise AssertionError(f"Table {number} not found in {pdf.name}")


class TestRegionsStopAtTheirOwnTable:
    """The region is a rectangle, but clipping text to it reinstated everything the
    growth loop had deliberately skipped in the neighbouring column."""

    def test_a_region_starts_at_its_caption(self):
        """Karaagac's Table 1 began eight lines early, carrying in "10 mm/min test
        speed", "2 J hammer" and "15 g" from the methods section — numbers with
        units, handed to the model as table contents."""
        lines = table(KARAAGAC, "1").text_lines
        assert lines[0].lower().startswith("table 1")
        joined = " ".join(lines)
        for stray in ("mm/min test speed", "hammer", "tempering chamber"):
            assert stray not in joined, f"methods prose leaked in: {stray}"

    def test_every_region_in_the_corpus_starts_at_its_caption(self):
        for pdf in sorted(PDFS.glob("*.pdf")):
            for region in pdf_tables.find_tables(pdf):
                first = region.text_lines[0] if region.text_lines else ""
                assert first.lower().lstrip().startswith("table"), \
                    f"{pdf.name} Table {region.number} starts: {first[:60]!r}"

    def test_section_headings_are_dropped(self):
        """"4. Results and discussion" is short enough to pass as a table cell, and
        in a two-column layout it sits level with the table."""
        lines = table(PDFS / "Root causes of post-consumer high-density polyethylene "
                             "failing in new bottles.pdf", "1").text_lines
        assert not [l for l in lines if pdf_tables.is_section_heading(l)]


class TestColumnsAreRebuiltFromThePage:
    """The bug this exists for: given a flat list of text lines, the model read the
    natural draw ratio column and reported it as the strain hardening modulus for
    eleven of twelve samples. Sample, property and number were all real — only the
    pairing was wrong, so every check passed."""

    def test_each_value_lands_under_its_own_heading(self):
        """Table 3 is Sample | NDR 80 °C | <Gp> 80 °C | NDR 23 °C | <Gp> 23 °C.
        The model reported 6,9 — the NDR — as the strain hardening modulus."""
        rows = pdf_tables.grid(GOBETTI, table(GOBETTI, "3"))
        heading = next(r for r in rows if "NDR" in " ".join(r))
        assert "NDR 80" in heading[1] and "< Gp > 80" in heading[2]
        row = next(r for r in rows if r and r[0] == "HDPE 1")
        assert "6,9" in row[1], row       # NDR 80 °C
        assert "12,4" in row[2], row      # <Gp> 80 °C — the one that was misread
        assert "4,4" in row[3], row       # NDR 23 °C
        assert "55,9" in row[4], row      # <Gp> 23 °C

    def test_a_value_keeps_its_uncertainty_in_one_cell(self):
        """"12,4", "±" and "0,8" are three words at three x-positions. Split across
        cells, the headings sit one pair out of step with the numbers below them —
        which is how 4,4 (NDR at 23 °C) was reported as <Gp> at 23 °C."""
        rows = pdf_tables.grid(GOBETTI, table(GOBETTI, "3"))
        row = next(r for r in rows if r and r[0] == "HDPE 1")
        assert row[2].replace(" ", "") == "12,4±0,8"

    def test_folding_halves_a_table_printed_with_separate_error_columns(self):
        rows = pdf_tables.grid(GOBETTI, table(GOBETTI, "3"))
        assert len(rows[0]) == 5, "four measurements plus the sample column"

    def test_a_column_of_negative_numbers_is_not_folded_away(self):
        """A bare minus sign was tempting to treat as an uncertainty marker."""
        folded = pdf_tables._merge_uncertainty_columns(
            [["Sample", "value", "delta"], ["A", "-5", "-2"], ["B", "-6", "-3"]])
        assert len(folded[0]) == 3

    def test_a_transposed_table_is_read_as_a_grid(self):
        """Assessment puts samples in COLUMNS and properties in rows — the opposite
        of Gobetti. Any code assuming "one row per sample" is wrong half the time."""
        rows = pdf_tables.grid(ASSESSMENT, table(ASSESSMENT, "2"))
        header = next(r for r in rows if "vPE-1" in " ".join(r))
        assert "vPE-2" in " ".join(header) and "rPE-B" in " ".join(header)
        modulus = next(r for r in rows if r[0].startswith("Tensile modulus"))
        assert "977" in modulus[1] and "1020" in modulus[2]

    def test_thin_spaces_inside_symbols_are_normalised(self):
        """Gobetti prints <Gp> with thin spaces. Invisible on the page, but a
        property name carrying one matches nothing typed anywhere else."""
        rows = pdf_tables.grid(GOBETTI, table(GOBETTI, "3"))
        heading = next(r for r in rows if "Gp" in " ".join(r))
        assert " " not in " ".join(heading)
        assert " " not in " ".join(heading)

    def test_a_left_aligned_heading_lands_over_its_own_figures(self):
        """The Pipe Compounds recipe left-aligns "PE100-RC" at x=294 over figures
        centred at x=309. With 8pt of slack the heading fell into the previous
        column, so its three blending partners came out as three columns all headed
        "m%" — indistinguishable, and no record in that table could be verified."""
        rows = pdf_tables.grid(PIPES, table(PIPES, "1"))
        header = next(r for r in rows if "PE100-RC" in " ".join(r))
        units = next(r for r in rows if r.count("m%") >= 2)
        for name in ("PE100-RC", "rPE-A", "rPE-B"):
            assert name in " ".join(header)
        # Each partner sits above its own "m%", so the three are tellable apart.
        assert [i for i, c in enumerate(header) if c.strip()] == \
               [i for i, c in enumerate(units) if c.strip()], (header, units)

    def test_the_grid_is_rectangular(self):
        for pdf, number in [(GOBETTI, "3"), (ASSESSMENT, "2"), (PIPES, "1")]:
            rows = pdf_tables.grid(pdf, table(pdf, number))
            widths = {len(r) for r in rows}
            assert len(widths) == 1, f"{pdf.name} T{number} ragged: {widths}"


class TestCountingWhatATableHolds:
    """The count sets the output budget. Under-counting cuts the reply off and
    loses records; over-counting invites the model to pad. Counting symbols in
    flattened text did both — 5 expected for a table the extractor read as 21."""

    @pytest.mark.parametrize("cell,is_value", [
        ("0,96 ± 0,01", True),
        ("≤3", True),                 # a bound, in Characterization's spec tables
        ("0.34a", True),              # a footnote letter marking provenance
        ("0.94–0.97", True),          # a range
        ("1040 ± 166 MPa", True),     # the unit printed inside the cell
        ("R-HDPE 1", False),          # a row label — has a digit, is not a value
        ("HDPE IM", False),
        ("NDR 80 °C [-]", False),     # a heading
        ("A25", False),
        ("-", False),                 # an empty cell
        ("", False),
    ])
    def test_a_label_with_a_digit_in_it_is_not_a_value(self, cell, is_value):
        import extract_tables
        assert bool(extract_tables.VALUE_CELL.match(cell)) is is_value

    @pytest.mark.parametrize("cell", [
        "1.34 × 105", "203.5 × 10−3", "8 × 103", "57 × 103", "1.6 x 10^-15",
    ])
    def test_scientific_notation_counts_as_a_value(self, cell):
        """Found on a paper held out of the design. Its molecular-weight tables are
        written this way throughout, and one registered as holding ZERO values —
        which sets an output budget for a table the system believes is empty and
        produces an answer key with nothing in it."""
        import extract_tables
        assert extract_tables.VALUE_CELL.match(cell), cell

    def test_the_count_matches_the_table(self):
        """Gobetti's Table 2 prints 44 values: 11 samples by 4 properties."""
        import extract_tables
        rows = pdf_tables.grid(GOBETTI, table(GOBETTI, "2"))
        count, basis = extract_tables.count_from_grid(rows)
        assert count == 44, rows[:3]
        assert basis == "cells"


class TestOutputThatCannotBeAMeasurement:
    """A small model asked for more rows than a table holds starts padding. Both
    of these were on the corpus, and both survive every later check."""

    def usable(self, records):
        import extract_tables
        return extract_tables.usable(records, [], "1")

    def test_a_record_with_no_value_is_dropped(self):
        """Karaagac's four-value table returned records with an empty value. The
        checks ask whether the value appears in the paper, and an empty string
        trivially does — so nothing downstream would catch it."""
        kept = self.usable([
            {"sample_id": "rPE-HD", "property": "MFI", "value": "0.34a"},
            {"sample_id": "rPE-HD", "property": "MFI", "value": ""},
            {"sample_id": "rPP", "property": "MFI", "value": "   "},
            {"sample_id": "C", "property": "MFI", "value": "-"},
        ])
        assert [r["value"] for r in kept] == ["0.34a"]

    def test_the_same_row_given_twice_is_recorded_once(self):
        """The Pipe Compounds recipe has three columns all headed "m%", so once
        the heading loses what distinguishes them the model emits the same record
        three times and coverage reads 258%."""
        kept = self.usable([{"sample_id": "A50", "property": "m%", "value": "50"}] * 3)
        assert len(kept) == 1

    def test_two_different_measurements_sharing_a_value_are_both_kept(self):
        kept = self.usable([
            {"sample_id": "A50", "property": "density", "value": "0,96"},
            {"sample_id": "A75", "property": "density", "value": "0,96"},
        ])
        assert len(kept) == 2

    def test_the_same_value_at_two_conditions_is_kept_twice(self):
        kept = self.usable([
            {"sample_id": "HDPE 1", "property": "NDR", "value": "4,1", "condition": "23 °C"},
            {"sample_id": "HDPE 1", "property": "NDR", "value": "4,1", "condition": "80 °C"},
        ])
        assert len(kept) == 2

    def test_dropping_is_reported_not_silent(self):
        import extract_tables
        warnings = []
        extract_tables.usable([{"sample_id": "x", "property": "y", "value": ""}],
                              warnings, "3")
        assert warnings and "Table 3" in warnings[0]


class TestThePromptsContainNoValuesToCopy:
    """A small model copies concrete examples out of its instructions and reports
    them as data.

    The text prompt illustrated formatting with "0,43 ± 0,02", "> 1000" and
    "1.34 x 10^5", and named "strain hardening modulus" as an example property.
    Run on a molecular-dynamics paper about the glass transition — which measures
    none of those — 73 of 113 records came back as "strain hardening modulus"
    carrying exactly those three values.

    It was invisible on the HDPE corpus, where that property is real and those
    numbers are real, so only a paper from another field could expose it. Examples
    in a prompt must be shapes, never values.
    """

    # Concrete values the prompts used to offer. Also the placeholder templates
    # that replaced them at the first attempt — the model copied "> <n>" out as
    # "> 0" and "< 0", which is the same fault wearing a different hat. A format
    # has to be described in words, not shown in a form that can be pasted.
    FORBIDDEN = ["0,43 ± 0,02", "> 1000", "1.34 x 10^5", "0,84 ± 0,03",
                 "<Gp> 23 °C", "cm3/10 min",
                 "<n> ± <n>", "> <n>", "<n> to <n>", "<n> x 10^<n>"]

    def prompts(self):
        import extract_tables
        import extract_text
        return {
            "extract_text RULES": extract_text.RULES,
            "extract_text samples": extract_text.prompt_samples("TEXT"),
            "extract_tables results": extract_tables.prompt_table("Table 1.", ["a|b"], []),
            "extract_tables recipe": extract_tables.prompt_table(
                "Table 1. List of compounds and their respective amounts.",
                ["a|b"], [], "recipe"),
        }

    @pytest.mark.parametrize("value", FORBIDDEN)
    def test_no_prompt_offers_a_value_worth_copying(self, value):
        for where, text in self.prompts().items():
            assert value not in text, f"{value!r} is still in {where}"

    def test_the_prompts_say_examples_are_not_data(self):
        joined = " ".join(" ".join(t.lower().split()) for t in self.prompts().values())
        assert "never a thing to report" in joined
        assert "nothing in these instructions is a value to report" in joined

    def test_the_text_prompt_forbids_unprinted_values_outright(self):
        import extract_text
        rules = " ".join(extract_text.RULES.lower().split())
        assert "never write a value that is not printed" in rules

    def test_the_format_is_still_explained(self):
        """Removing the examples must not remove the instruction. The uncertainty,
        the comparator and the paper's own decimal separator all still have to
        survive extraction."""
        rules = " ".join(__import__("extract_text").RULES.lower().split())
        assert "decimal separator" in rules and "uncertainty" in rules


class TestTheModelIsToldWhatKindOfTableItIsReading:
    """Karaagac's materials key prints four values and the extractor returned
    twelve, treating the abbreviation column — "rPP", "C" — as a property. The
    table was described to the model as though it were results, because nothing
    told it otherwise."""

    def prompt(self, caption):
        import extract_tables
        return extract_tables.prompt_table(
            caption, ["Materials | Abbreviation | MFI", "x | rPP | >20b"], [],
            trust.classify_table(caption))

    def test_a_materials_key_is_told_the_short_name_is_not_a_property(self):
        text = self.prompt("Table 1. Used materials, sample specifications and abbreviation.")
        assert "never produce a record whose property is a short name" in text.lower()

    def test_a_reference_table_is_told_the_values_are_not_this_papers(self):
        text = self.prompt("Table 1. Typical ranges. Data are taken from [16,19,20].")
        assert "not measurements made in this study" in text.lower()
        assert "never pick one end of a range" in text.lower()

    def test_a_recipe_is_told_its_numbers_are_composition(self):
        text = self.prompt("Table 1. List of compounds and their respective amounts "
                           "of blending partners.")
        assert "composition, not measurements" in text.lower()

    def test_a_results_table_gets_no_special_pleading(self):
        text = self.prompt("Table 3. Mean values of melting peak temperature derived from DSC.")
        for other in ("KEY, not results", "This table is a RECIPE", "taken from OTHER sources"):
            assert other not in text

    def test_a_spanning_heading_is_explained(self):
        """One step closer heads "< Gp> in MPa" over two sub-columns, Longitudinal
        and Circumferential. Reported as one property, the same material ends up
        with two different values for it and no way to tell which is which."""
        text = " ".join(self.prompt("Table 1 Strain hardening moduli.").lower().split())
        assert "span several columns" in text
        assert "is two properties, not one" in text

    def test_a_grouped_recipe_is_explained(self):
        """Root causes' Table 1 has a "Step" column (R1, R2, R3) spanning several
        rows and a "Sample" column beside it. The model reported the group, giving
        five different values all attributed to "R1".

        The guidance belongs to recipes, not to every table. Put in the general
        preamble it misfired on the Pipe Compounds recipe — which has ONE label
        column — and the model reported the ingredient as the sample, losing which
        compound each amount belonged to."""
        text = " ".join(self.prompt("Table 1 Sample nomenclature.").lower().split())
        assert "two label columns" in text
        assert "use the more specific one" in text

    def test_a_recipe_row_is_the_compound_not_the_ingredient(self):
        """"A25 | 75 | 25" under "PE100-RC | rPE-A" means A25 is 75% PE100-RC —
        not that PE100-RC is a sample whose value is 75."""
        text = " ".join(self.prompt("Table 1. List of compounds and their "
                                    "respective amounts of blending partners.")
                        .lower().split())
        assert "the row label is the compound" in text
        assert "never the other way round" in text

    def test_a_results_table_is_not_told_about_recipes(self):
        text = self.prompt("Table 3. Mean values derived from DSC.")
        assert "two label columns" not in text

    def test_every_prompt_forbids_inventing_more_rows_than_the_table_has(self):
        text = " ".join(self.prompt("Table 2. Tensile properties.").lower().split())
        assert "do not produce more records than the table has numbers" in text


class TestVerifyingAValueAgainstItsOwnCell:
    """The requirement: a missing record is acceptable, a wrong one is not, and
    anything uncertain must be flagged rather than trusted. So nothing is accepted
    without a human unless its value matches the cell it names."""

    def grid(self):
        return [
            ["Sample", "NDR 80 °C [-]", "< Gp > 80 °C [MPa]"],
            ["HDPE 1", "6,9 ± 0,1", "12,4 ± 0,8"],
            ["HDPE 2", "6,4 ± 0,3", "15,0 ± 0,3"],
        ]

    def verify(self, **record):
        import check_tables
        return check_tables.verify(record, {"3": self.grid()})

    def test_a_matching_value_is_confirmed(self):
        import check_tables
        verdict, _ = self.verify(location="Table 3, row HDPE 1, column < Gp > 80 °C",
                                 value="12,4 ± 0,8", sample_id="HDPE 1")
        assert verdict == check_tables.AGREES

    def test_the_wrong_column_is_caught(self):
        """6,9 is the natural draw ratio, not the strain hardening modulus. This is
        the error that passed every other check, because the sample, the property
        and the number were all real."""
        import check_tables
        verdict, why = self.verify(location="Table 3, row HDPE 1, column < Gp > 80 °C",
                                   value="6,9 ± 0,1", sample_id="HDPE 1")
        assert verdict == check_tables.DISAGREES
        assert "12,4" in why, why

    def test_an_unfindable_cell_is_not_silently_accepted(self):
        import check_tables
        verdict, _ = self.verify(location="Table 3, row HDPE 9, column Density",
                                 value="0,96", sample_id="HDPE 9")
        assert verdict == check_tables.UNRESOLVED

    def test_the_sample_is_used_when_the_location_names_a_heading(self):
        """Karaagac's records all said "row Materials" — the header — so none of
        that paper's 20 records could be checked at all."""
        import check_tables
        verdict, _ = self.verify(location="Table 3, row Sample, column NDR 80 °C",
                                 value="6,4 ± 0,3", sample_id="HDPE 2")
        assert verdict == check_tables.AGREES

    def test_a_heading_shared_by_several_columns_is_refused(self):
        """The Pipe Compounds recipe heads three columns "m%", one per blending
        partner. Picking the first would confirm one record and quietly
        mis-confirm the other two."""
        import check_tables
        grid = [["Sample", "m%", "m%", "m%"], ["A25", "75", "25", "-"]]
        verdict, _ = check_tables.verify(
            {"location": "Table 1, row A25, column m%", "value": "25",
             "sample_id": "A25"}, {"1": grid})
        assert verdict == check_tables.UNRESOLVED

    @pytest.mark.parametrize("heading,expected", [("σγ", 3), ("εB", 2), ("Et", 1)])
    def test_a_greek_property_name_can_be_found(self, heading, expected):
        """Reducing headings to [a-z0-9] turned "σγ" into the empty string, so that
        column could never be located and every record carrying it went unverified.
        Real property names in this field are full of Greek letters."""
        import check_tables
        grid = [[" ", "Et", "εB", "σγ"], ["Parallel cut", "1040", "1120", "23"]]
        assert check_tables.find_column(grid, heading) == expected

    def test_a_caption_mentioning_a_heading_does_not_make_it_ambiguous(self):
        """A caption is one wide run of text across the whole table, so its words
        land in every column. Gobetti's Table 1 is captioned "Recipe, density, Melt
        Volume Rate MVR and Melt Flow Rate MFR" — which put "MVR" into several
        columns at once and left all 53 of that table's records unverified."""
        import check_tables
        grid = [
            ["Recipe, density, Melt", "Volume Rate MVR and", "Melt Flow Rate MFR"],
            ["Sample", "Density", "MVR"],
            ["R-HDPE 1", "0,96", "0,84"],
        ]
        assert check_tables.find_column(grid, "MVR") == 2

    def test_two_columns_with_the_same_heading_are_still_refused(self):
        import check_tables
        grid = [["Sample", "m%", "m%"], ["A25", "75", "25"]]
        assert check_tables.find_column(grid, "m%") == check_tables.AMBIGUOUS

    def test_a_short_heading_does_not_match_any_column_by_accident(self):
        """"m%" reduces to "m", which as a substring matched the label column —
        whose header contained an "m" from the word "compounds"."""
        import check_tables
        assert check_tables.find_column(
            [["List of compounds", "m%"], ["A25", "75"]], "m%") == 1


class TestAttributingAValueToTheRightMaterial:
    """Root causes' Table 1 has a "Step" column (R1, R2, R3) spanning rows beside a
    "Sample" column (U0, U25, U40). The model reported the group, so five different
    BPE contents came back all attributed to "R1"."""

    GRID = [
        ["Step", "Sample", "BPE content"],
        ["R1", "U0", "100"],
        ["", "U25", "75"],
        ["", "U40", "60"],
    ]

    def repair(self, records):
        import run_tables
        return run_tables.repair_sample_ids(records, {"1": self.GRID}), records

    def test_a_group_label_is_replaced_by_the_row_that_prints_the_value(self):
        records = [{"sample_id": "R1", "value": "75",
                    "location": "Table 1, row U25, column BPE content"}]
        fixed, records = self.repair(records)
        assert fixed == 1
        assert records[0]["sample_id"] == "U25"
        assert records[0]["sample_id_original"] == "R1", "the original must be kept"

    def test_a_correct_attribution_is_left_alone(self):
        records = [{"sample_id": "U0", "value": "100",
                    "location": "Table 1, row U0, column BPE content"}]
        fixed, records = self.repair(records)
        assert fixed == 0 and records[0]["sample_id"] == "U0"

    def test_nothing_is_changed_when_neither_row_prints_the_value(self):
        """If the value is in neither candidate the record is wrong in some other
        way, and guessing a new material for it would only hide that."""
        records = [{"sample_id": "R1", "value": "999",
                    "location": "Table 1, row U25, column BPE content"}]
        fixed, records = self.repair(records)
        assert fixed == 0 and records[0]["sample_id"] == "R1"


class TestTheContextWindowIsCheckedBeforeRunning:
    """Ollama does not error when a request exceeds its window — it drops tokens
    from the front of the prompt, which is where the instructions and the roster
    are, and keeps generating. One run lost 69 of 73 records that way and the only
    symptom was a low count that looked like a difficult paper."""

    def fake_show(self, monkeypatch, window):
        import llm

        class Reply:
            def json(self):
                return {"model_info": {"llama.context_length": window}}

        class FakeHttpx:
            @staticmethod
            def post(*args, **kwargs):
                return Reply()

        monkeypatch.setitem(sys.modules, "httpx", FakeHttpx)
        return llm

    def test_a_window_that_is_too_small_stops_the_run(self, monkeypatch):
        llm = self.fake_show(monkeypatch, 4096)
        problems = llm.check_context_window()
        assert problems and "4,096" in problems[0]
        assert "num_ctx" in problems[0], "must say how to fix it"

    def test_a_window_with_room_is_accepted(self, monkeypatch):
        llm = self.fake_show(monkeypatch, 16384)
        assert llm.check_context_window() == []

    def test_a_server_that_cannot_be_asked_is_not_an_error(self, monkeypatch):
        """Not every provider is Ollama, and an unanswerable question is not a
        reason to refuse to run."""
        import llm

        class Broken:
            @staticmethod
            def post(*args, **kwargs):
                raise OSError("no such host")

        monkeypatch.setitem(sys.modules, "httpx", Broken)
        assert llm.check_context_window() == []


class TestTheRosterComesFromTheTables:
    """Reading material names out of the prose produced 42 materials for a paper
    describing eleven. Six of the ten papers print the list outright."""

    def test_a_recipe_table_supplies_the_roster(self):
        """Pipe Compounds' only table is a formulation — useless as measurements,
        and the best roster source in the paper."""
        names = roster.from_tables(PIPES)["names"]
        assert set(names) == {"A25", "A50", "A75", "B25", "B50", "B75"}

    def test_a_materials_key_supplies_the_short_names(self):
        """Karaagac's key maps a description to the abbreviation the rest of the
        paper uses, so the row label is not the name — taking row labels found
        nothing at all."""
        names = roster.from_tables(KARAAGAC)["names"]
        for expected in ("rPE-HD", "rPP", "vPE-HD"):
            assert expected in names, names

    def test_a_transposed_table_supplies_its_column_headings(self):
        names = roster.from_tables(ASSESSMENT)["names"]
        assert {"vPE-1", "vPE-2", "rPE-A", "rPE-B"} <= set(names)

    def test_a_paper_with_no_roster_says_so(self):
        """Defining quality names no samples. That is worth knowing: every name the
        model offers for it is unverifiable, not merely suspect."""
        result = roster.from_tables(
            PDFS / "Defining quality by quantifying degradation in the mechanical "
                   "recycling of polyethylene.pdf")
        assert result["names"] == [] and result["sources"] == []

    @pytest.mark.parametrize("junk", [
        "212.9 ±1.9", ">20b", "(tempered) [◦C]", "Yield stress [MPa]",
        "Table 1", "Mean", "Sample",
        # From a paper held out of the design, where a misaligned header turned
        # table furniture into "materials". Both would have been handed to the
        # model as names to prefer, which invites them back in the answer.
        "Test method BL3", "viscosity and Mark–Houwink",
        "Molecular weight and relaxation", "Comparing Mw obtained from GPC",
    ])
    def test_a_label_that_is_not_a_material_is_not_a_material(self, junk):
        assert not roster.plausible(junk)

    def test_a_held_out_paper_yields_its_real_samples(self):
        """The whole system was designed by studying ten papers. This one was not
        among them — it is the check that the rules describe scientific tables
        rather than those ten."""
        unseen = ROOT / "corpus" / "pdfs"
        pdfs = list(unseen.glob("*.pdf")) if unseen.exists() else []
        if not pdfs:
            pytest.skip("no held-out paper available")
        names = set(roster.from_tables(pdfs[0])["names"])
        assert {"BL3", "BL4", "EX3"} <= names, names

    @pytest.mark.parametrize("name", [
        "R-HDPE 8", "PE100 + 5% R-LDPE", "rPE-HD", "A25", "U10P05", "vPE-1",
    ])
    def test_real_names_survive_the_filter(self, name):
        assert roster.plausible(name)

    def test_a_name_only_the_prose_offers_must_be_in_the_paper(self):
        """The table prompt asks the model to prefer roster names, so a fabricated
        entry in the roster invites the same fabrication back in the answer."""
        printed = {"names": ["R-HDPE 1"], "where": {}, "sources": ["Table 1"]}
        merged = roster.merge(printed, ["PE100", "R-HDPE 15"],
                              "Samples R-HDPE 1 and PE100 were tested.")
        assert merged["from_prose_only"] == ["PE100"]
        assert merged["invented"] == ["R-HDPE 15"]

    def test_a_real_material_missing_from_every_table_is_still_kept(self):
        """Gobetti discusses PE100 and R-LDPE without tabulating them. Dropping
        prose-only names outright would lose those records."""
        printed = {"names": [], "where": {}, "sources": []}
        merged = roster.merge(printed, ["R-LDPE"], "blended with R-LDPE at 5%")
        assert merged["names"] == ["R-LDPE"]


class TestIsTheSampleReal:
    """Fabricated sample names were the largest single source of wrong records."""

    PAPER = "Samples R-HDPE 1 and R-HDPE 8 were tested, plus PE100 + 5% R-LDPE."

    @pytest.mark.parametrize("name", ["R-HDPE 1", "R-HDPE 8", "PE100 + 5% R-LDPE"])
    def test_a_real_name_is_found(self, name):
        assert trust.appears_in(name, self.PAPER)

    @pytest.mark.parametrize("name", ["R-HDPE 9", "R-HDPE 14", "B15", "PCR1"])
    def test_an_invented_name_is_not(self, name):
        assert not trust.appears_in(name, self.PAPER)

    def test_spacing_does_not_hide_a_real_name(self):
        """"PE100 + 5% R-LDPE" is printed with varying spacing; a literal search
        misses it and rejects a genuine material."""
        assert trust.appears_in("PE100 + 5% R-LDPE", "... PE100  +  5%  R-LDPE ...")

    def test_a_number_next_to_a_name_does_not_invent_one(self):
        """Normalising to bare alphanumerics makes "R-HDPE 1  0,96" contain
        "rhdpe10", so a fabricated "R-HDPE 10" gets laundered into a verified one.
        That is worse than missing a real name."""
        assert not trust.appears_in("R-HDPE 10", "R-HDPE 1 0,96 g/cm3")

    def test_placeholders_are_never_treated_as_samples(self):
        checked = trust.check_names(["UNRESOLVED", "R-HDPE 1"], self.PAPER)
        assert checked["UNRESOLVED"] is False


class TestWhichTableIsWhich:
    """Four kinds occur in the corpus and only one holds this paper's measurements.
    All four pass "is this value printed in the paper?" — which is the only
    question the system used to ask."""

    @pytest.mark.parametrize("caption,kind", [
        ("Table 3. Mean values of melting peak temperature Tm derived from DSC.", trust.RESULTS),
        ("Table 2. Tensile and Charpy notched impact properties.", trust.RESULTS),
        ("Table 1. List of compounds and their respective amounts of blending partners.", trust.RECIPE),
        ("Table 1 Sample nomenclature for R1, R2 and R3.", trust.RECIPE),
        ("Table 1. Used materials, sample specifications and abbreviation.", trust.MATERIALS_KEY),
        ("Table 1. Overview of relevant properties of virgin PE and PP resins including "
         "typical ranges. Data are taken from [16,19,20].", trust.REFERENCE),
        ("Table 2. Overview of rPE and rPP sample materials including relevant information "
         "retrieved from their respective technical data sheets.", trust.REFERENCE),
    ])
    def test_captions_announce_the_kind(self, caption, kind):
        assert trust.classify_table(caption) == kind


class TestTheDecision:
    NAMES = {"R-HDPE 1": True, "R-HDPE 9": False, "UNRESOLVED": False}

    def record(self, **kw):
        base = {"sample_id": "R-HDPE 1", "property": "density", "value": "0,96",
                "found_by": "tables", "location": "Table 2, row R-HDPE 1"}
        base.update(kw)
        return base

    def test_a_results_table_value_for_a_real_sample_is_accepted(self):
        verdict, _ = trust.decide(self.record(), self.NAMES, {"2": trust.RESULTS})
        assert verdict == trust.ACCEPT

    def test_an_invented_sample_is_rejected_whatever_the_source(self):
        verdict, why = trust.decide(self.record(sample_id="R-HDPE 9"),
                                    self.NAMES, {"2": trust.RESULTS})
        assert verdict == trust.REJECT and "nowhere in the paper" in why

    def test_prose_is_kept_but_sent_for_review(self):
        """Six of ten papers have no results table. Rejecting prose would return
        nothing for them — Root causes has 419 records and scored zero."""
        verdict, _ = trust.decide(self.record(found_by="text", location=""),
                                  self.NAMES, {})
        assert verdict == trust.REVIEW

    def test_literature_values_are_not_recorded_as_this_papers_own(self):
        verdict, why = trust.decide(self.record(location="Table 1, row PE-HD"),
                                    self.NAMES, {"1": trust.REFERENCE})
        assert verdict == trust.REVIEW and "data-sheet" in why

    def test_a_composition_figure_is_not_a_measurement(self):
        verdict, why = trust.decide(
            self.record(property="PP content", value="7.5", location="Table 1, row R2"),
            self.NAMES, {"1": trust.RECIPE})
        assert verdict == trust.REVIEW and "how the sample was made" in why

    def test_a_measured_value_sharing_a_grid_with_a_recipe_is_still_measured(self):
        """Gobetti's Table 1 is captioned "Recipe, density, Melt Volume Rate MVR …" —
        composition and measurements in one grid. Judging the whole table demoted 22
        real density and MVR values."""
        verdict, _ = trust.decide(
            self.record(property="density", location="Table 1, row R-HDPE 1"),
            self.NAMES, {"1": trust.RECIPE})
        assert verdict == trust.ACCEPT

    def test_an_unattributed_value_goes_to_a_human(self):
        verdict, _ = trust.decide(self.record(sample_id="UNRESOLVED"), self.NAMES, {})
        assert verdict == trust.REVIEW
