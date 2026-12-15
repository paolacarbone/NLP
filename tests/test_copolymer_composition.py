"""The copolymer composition field, added at the domain advisor's request.

His point: the monomers used during polymerisation have a large effect on the
polymer's properties, so where a paper reports them they must be captured.

The engineering risk is not extracting it — it is confusing it with the existing
`composition` field, which sounds almost identical and means something physically
different. A blend is separate polymers stirred together; a copolymer is different
monomers built into one chain. Recording one as the other would be worse than
recording neither, because it would look correct.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from extract_text import (  # noqa: E402
    FIELD_PRIORITY, METADATA_FIELDS, _looks_like_a_blend,
    _not_a_chain_composition, prompt_samples)


FIELD_NAMES = [name for name, _ in METADATA_FIELDS]


class TestTheFieldExists:
    def test_it_is_in_the_schema(self):
        assert "copolymer_composition" in FIELD_NAMES

    def test_it_is_kept_separate_from_composition(self):
        """Merging them would lose exactly the distinction that was asked for."""
        assert "composition" in FIELD_NAMES
        assert FIELD_NAMES.count("copolymer_composition") == 1

    def test_it_is_shown_near_the_front(self):
        """He asked for it in the 'essential' or 'composition' grouping."""
        assert "copolymer_composition" in FIELD_PRIORITY
        assert FIELD_PRIORITY.index("copolymer_composition") <= \
            FIELD_PRIORITY.index("composition")

    def test_the_model_is_told_the_difference(self):
        prompt = prompt_samples("some paper text")
        assert "copolymer_composition" in prompt
        # The prompt must contrast the two, not merely list both.
        assert "polymerised" in prompt or "polymerisation" in prompt
        assert "blend" in prompt.lower()

    def test_the_model_is_told_not_to_guess_it(self):
        """Most papers will not report it; a guessed monomer ratio is dangerous."""
        prompt = " ".join(prompt_samples("text").split())     # ignore line wrapping
        assert "not_reported" in prompt
        assert "Do not guess it from the polymer's name" in prompt


class TestBlendsAreNotCopolymers:
    """The confusion detector. Flags for review; never rewrites."""

    @pytest.mark.parametrize("value", [
        "PE100 + 5 wt% recycled LDPE",
        "HDPE blended with 10% PP",
        "a blend of rPE-HD and rPP",
        "HDPE + 0.5% black masterbatch",
        "PP with talc filler",
        "rHDPE/rPP blend with compatibiliser",
        "LDPE + 20 wt% LLDPE",
    ])
    def test_a_blend_recipe_is_flagged(self, value):
        assert _looks_like_a_blend(value), f"should have been flagged: {value}"

    @pytest.mark.parametrize("value", [
        "ethylene with 2 mol% 1-hexene",
        "ethylene-co-1-octene, 3 mol% octene",
        "100% propylene",
        "90% propylene, 10% ethylene",
        "ethylene and 1-butene",
        "propylene homopolymer",
    ])
    def test_a_real_copolymer_composition_is_left_alone(self, value):
        assert not _looks_like_a_blend(value), f"wrongly flagged: {value}"

    @pytest.mark.parametrize("value", ["", None, "not_reported", "   "])
    def test_an_empty_field_is_not_a_problem(self, value):
        """Most papers will not report this. Silence must not become a warning."""
        assert not _looks_like_a_blend(value)

    def test_the_advisors_own_examples_pass(self):
        """The two he wrote in his email, which must both be accepted as valid."""
        assert not _looks_like_a_blend("100% PP")
        assert not _looks_like_a_blend("90% PP and 10% PE")


class TestSolutionsAreNotCopolymers:
    """The second confusion, named directly: this is "quite different to the
    solution composition sections we have so far". A concentration in a solvent
    belongs in `state`."""

    @pytest.mark.parametrize("value", [
        "1 mg/mL in trichlorobenzene",
        "dissolved in decalin",
        "0.5 g/L solution in xylene",
        "2 mg/mL TCB",
    ])
    def test_a_solution_is_flagged(self, value):
        assert "state" in _not_a_chain_composition(value)

    def test_the_reason_says_where_it_should_go(self):
        """A reviewer should not have to work out which field was meant."""
        assert "composition" in _not_a_chain_composition("PE100 + 5 wt% LDPE")
        assert "state" in _not_a_chain_composition("dissolved in TCB")

    def test_a_real_copolymer_is_still_accepted(self):
        assert _not_a_chain_composition("ethylene with 2 mol% 1-hexene") == ""

    @pytest.mark.parametrize("value", [
        "solution SBR, 25% styrene",
        "solution styrene butadiene rubber with 21 wt% styrene",
        "solution polymerised, 40% styrene / 60% butadiene",
        "S-SBR, 15% styrene content",
    ])
    def test_solution_polymerised_is_not_a_solution(self, value):
        """"Solution SBR" says how the polymer was MADE, not what it was dissolved
        in. Caught on the example paper the group sent — an earlier version of this
        check flagged every one of these, which would have made the field useless
        for exactly the material they used to explain why they wanted it."""
        assert _not_a_chain_composition(value) == "", f"wrongly flagged: {value}"
