"""Splitting a paper up, and working out how many materials it contains.

Most of these tests exist because of a specific failure found on a real paper.
Each one names it.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from extract_text import (  # noqa: E402
    chunk_by_section, chunk_text, find_near_duplicates, find_sections,
    merge_properties, merge_samples, name_key, strip_back_matter,
    strip_repeat_suffix)


class TestBackMatter:
    """Publishers format the references heading differently; all must be found."""

    @pytest.mark.parametrize("heading", [
        "References",           # Springer
        "## References",        # Nature, from HTML
        "■REFERENCES",          # ACS
        "6. References",        # numbered
        "REFERENCES",
        "Bibliography",
        "Acknowledgements",
    ])
    def test_every_publisher_style(self, heading):
        body = "Results here. " * 200
        text = body + f"\n{heading}\n" + "1. Someone et al. " * 100
        kept, dropped = strip_back_matter(text)
        assert dropped > 0
        assert "Someone et al" not in kept

    def test_the_word_references_in_the_body_is_not_a_heading(self):
        text = ("We compared our references to prior work. " * 100)
        kept, dropped = strip_back_matter(text)
        assert dropped == 0

    def test_a_heading_too_early_is_ignored(self):
        # An HTML navigation menu can put "References" near the top; cutting there
        # would discard the entire paper.
        text = "\nReferences\n" + ("Real content. " * 500)
        kept, dropped = strip_back_matter(text)
        assert dropped == 0
        assert "Real content" in kept


class TestChunking:
    def test_short_text_is_one_chunk(self):
        assert len(chunk_text("short", 1000)) == 1

    def test_a_paragraph_longer_than_a_chunk_is_still_split(self):
        chunks = chunk_text("x" * 5000, 1000)
        assert all(len(c) <= 1000 for c in chunks)
        assert sum(len(c) for c in chunks) == 5000

    def test_sections_are_found(self):
        text = ("Abstract\nWe did things.\n\nIntroduction\nBackground here.\n\n"
                "Experimental\nWe measured.\n\nResults and discussion\nWe found.\n\n"
                "Conclusion\nDone.")
        names = [name for name, _ in find_sections(text)]
        assert "Abstract" in names and "Experimental" in names
        assert "Results And Discussion" in names

    def test_section_chunks_carry_the_abstract_as_context(self):
        text = ("Abstract\nThe paper studies rPE-A.\n\nIntroduction\nBackground.\n\n"
                "Results\nrPE-A had a density of 0.95.")
        chunks = chunk_by_section(text, 4000)
        assert chunks
        assert all("CONTEXT" in c for c in chunks)
        assert all("rPE-A" in c for c in chunks)      # the abstract travels along

    def test_the_abstract_is_marked_do_not_extract(self):
        # Without this the abstract's values are extracted once per chunk and
        # appear as duplicates.
        text = ("Abstract\nDensity was 0.95.\n\nIntroduction\nA.\n\nResults\nB.")
        for chunk in chunk_by_section(text, 4000):
            assert "Do NOT" in chunk

    def test_a_paper_without_headings_falls_back(self):
        assert chunk_by_section("just some text with no headings at all", 4000) == []


class TestMaterialNames:
    @pytest.mark.parametrize("raw,base", [
        ("rPE-A sample 1", "rPE-A"),
        ("rPE-E1 sample 2", "rPE-E1"),
        ("R-HDPE 8 specimen 3", "R-HDPE 8"),
        ("PE100 replicate 2", "PE100"),
        ("rPE-A (sample 1)", "rPE-A"),
        ("rPE-A sample 1 run 2", "rPE-A"),          # stacked suffixes
    ])
    def test_repeat_measurements_are_not_separate_materials(self, raw, base):
        assert strip_repeat_suffix(raw) == base

    @pytest.mark.parametrize("name", ["rPE-E1", "R-HDPE 8", "B15", "PE100 + 5% R-LDPE"])
    def test_real_names_are_left_alone(self, name):
        assert strip_repeat_suffix(name) == name

    def test_the_gall_case(self):
        """Ten materials came back as thirty: each listed plus 'sample 1' and 'sample 2'."""
        real = ["rPE-A", "rPE-C", "rPE-E1", "rPE-E2", "rPP-A", "rPP-C"]
        groups = [[{"sample_name": n} for n in real],
                  [{"sample_name": f"{n} sample {i}"} for n in real for i in (1, 2)]]
        merged = merge_samples(groups)
        assert len(merged) == len(real)
        names = {s["sample_name"] for s in merged}
        assert "rPE-E1" in names and "rPE-E2" in names   # kept apart

    def test_the_most_common_spelling_wins_not_the_longest(self):
        """A stray apostrophe made "R-HDPE 2'" beat "R-HDPE 2", which then failed
        to match the name used when extracting values."""
        merged = merge_samples([
            [{"sample_name": "R-HDPE 2", "polymer_type": "HDPE"}],
            [{"sample_name": "R-HDPE 2'", "composition": "blend"}],
            [{"sample_name": "R-HDPE 2", "source": "recyclate"}]])
        assert merged[0]["sample_name"] == "R-HDPE 2"
        # and the description from every mention is kept
        assert merged[0]["composition"] == "blend"
        assert merged[0]["source"] == "recyclate"

    def test_descriptions_merge_across_chunks(self):
        merged = merge_samples([
            [{"sample_name": "rPE-A", "polymer_type": "HDPE"}],
            [{"sample_name": "rPE-A", "composition": "3 wt% LDPE"}]])
        assert len(merged) == 1
        assert merged[0]["polymer_type"] == "HDPE"
        assert merged[0]["composition"] == "3 wt% LDPE"

    def test_not_reported_does_not_overwrite_a_real_value(self):
        merged = merge_samples([
            [{"sample_name": "A", "source": "virgin"}],
            [{"sample_name": "A", "source": "not_reported"}]])
        assert merged[0]["source"] == "virgin"


class TestNearDuplicates:
    def test_a_naming_variant_is_flagged(self):
        pairs = find_near_duplicates(["PE100 + 5% R-LDPE", "PE100 + R-LDPE"])
        assert len(pairs) == 1

    @pytest.mark.parametrize("names", [
        ["PE100 + 5% R-LDPE", "PE100 + 10% R-LDPE"],   # different blends
        ["R-HDPE 1", "R-HDPE 2"],                       # different materials
        ["rPE-E1", "rPE-E2"],
    ])
    def test_genuinely_different_materials_are_not_flagged(self, names):
        assert find_near_duplicates(names) == []

    def test_name_key_ignores_punctuation_and_case(self):
        assert name_key("R-HDPE 8") == name_key("r hdpe 8") == name_key("R-HDPE8")


def test_property_rosters_merge_and_union_their_abbreviations():
    merged = merge_properties([
        {"name": "strain hardening modulus", "abbreviations": ["<Gp>"]},
        {"name": "strain hardening modulus", "abbreviations": ["Gp"]},
        {"name": "natural draw ratio", "abbreviations": ["NDR"]}])
    assert len(merged) == 2
    shm = next(p for p in merged if "strain" in p["name"])
    assert set(shm["abbreviations"]) == {"<Gp>", "Gp"}


class TestTableCompleteness:
    """Knowing how many values a table prints, so a bad read is visible."""

    def test_counting_uncertainties_is_exact_when_every_value_has_one(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
        from extract_tables import count_expected_values

        rows = ["Sample  Low temp [°C]  Crystallinity [%]"] + [
            f"R-HDPE {i}  124,{i} ± 1,1  56,{i} ± 1,7" for i in range(1, 12)]
        count, basis = count_expected_values(rows)
        assert basis == "uncertainties"
        assert count == 22            # 11 rows x 2 measurements

    def test_a_table_without_uncertainties_falls_back_and_says_so(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
        from extract_tables import count_expected_values

        rows = ["Sample  MFR  Charpy"] + [f"rPE-{c}  {i}.5  {20+i}" for i, c in
                                          enumerate("ACDEF", start=1)]
        count, basis = count_expected_values(rows)
        assert basis == "numbers"
        assert count > 0


class TestTableRegions:
    """Finding where a table starts and stops in the PDF."""

    def test_a_table_row_is_not_mistaken_for_prose(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
        from backend.pdf_tables import looks_like_prose

        # This exact row ended Table 1 early: long and wordy, but its cells are
        # on separate lines.
        row = "R-HDPE 1\n0\n51\n48\n0.5% black masterbatch\n0.25% anti-moisture masterbatch"
        assert looks_like_prose(row) is False

    def test_a_real_paragraph_is_recognised(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
        from backend.pdf_tables import looks_like_prose

        para = ("Tensile test at room temperature is performed on a Zwick\n"
                "Roell dynamometer, model Z005 to determine the natural\n"
                "Draw Ratio (NDR) and the strain hardening modulus by")
        assert looks_like_prose(para) is True

    def test_captions_are_distinguished_from_mentions_in_the_text(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
        from backend.pdf_tables import is_caption

        assert is_caption("Table 2  Thermal Behaviour results") is not None
        assert is_caption("Table 1 shows the sample nomenclature of R1") is None
