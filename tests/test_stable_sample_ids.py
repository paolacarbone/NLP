"""The same material must keep the same identifier.

Sample identifiers were allocated as running numbers, one past the highest already
in the database. Every reload therefore issued fresh identifiers for materials that
had not changed: re-running `--load` over unchanged extractions renumbered 103 of
216 samples and rewrote 2,226 lines of the delivered dataset, in a diff where
nothing had actually happened.

Two consequences, both bad. The delivered file could not be checked for real
changes, because it changed every time regardless. And an identifier could not be
cited — quoting "S2044" in a report was true only until the next run.

Identifiers are now derived from the DOI and the material name, so they are stable
across runs and across machines.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "scripts"))

import load_from_pipeline as L  # noqa: E402


# --- Stability --------------------------------------------------------------

def test_the_same_material_gets_the_same_id_every_time():
    a = L.sample_uid_for("10.1007/x", "R-HDPE 1")
    b = L.sample_uid_for("10.1007/x", "R-HDPE 1")
    assert a == b


def test_the_id_does_not_depend_on_what_else_is_in_the_database():
    """The old scheme's defect: identifiers moved when unrelated rows were added."""
    before = L.sample_uid_for("10.1007/x", "R-HDPE 1")
    for i in range(50):
        L.sample_uid_for("10.1007/other", f"filler {i}")
    assert L.sample_uid_for("10.1007/x", "R-HDPE 1") == before


def test_the_same_name_in_two_papers_gets_two_ids():
    """Papers label materials 'A' and 'B'; a name-only key would merge them."""
    assert L.sample_uid_for("10.1007/x", "A") != L.sample_uid_for("10.1007/y", "A")


def test_two_materials_in_one_paper_get_two_ids():
    assert L.sample_uid_for("10.1007/x", "A") != L.sample_uid_for("10.1007/x", "B")


def test_the_id_has_the_documented_shape():
    uid = L.sample_uid_for("10.1007/x", "R-HDPE 1")
    assert uid.startswith(L.SAMPLE_ID_PREFIX)
    assert uid[1:].isdigit()
    assert len(uid[1:]) == L.SAMPLE_ID_DIGITS


# --- Collisions -------------------------------------------------------------

def test_the_identifier_space_is_wide_enough_for_the_corpus():
    """4 digits gave 10,000 slots for 216 materials, and duly collided.

    By the birthday argument the chance of at least one collision among n items in
    N slots is roughly 1 - exp(-n^2 / 2N). At n=216, N=10^4 that is about 90%.
    """
    import math
    n, N = 250, 10 ** L.SAMPLE_ID_DIGITS
    risk = 1 - math.exp(-(n ** 2) / (2 * N))
    assert risk < 0.001, f"collision risk {risk:.1%} is too high for this corpus"


def test_a_collision_within_a_paper_is_resolved_not_merged(monkeypatch):
    """One collision, then normal hashing: the second material moves aside."""
    real = L.sample_uid_for
    calls = {"n": 0}

    def collide_once(doi, name):
        calls["n"] += 1
        return "S00000001" if calls["n"] <= 2 else real(doi, name)

    monkeypatch.setattr(L, "sample_uid_for", collide_once)
    used = {}
    first = L.unique_uid("10.1007/x", "A", used)
    second = L.unique_uid("10.1007/x", "B", used)
    assert first != second, "two materials were merged under one identifier"


def test_hopeless_collision_raises_rather_than_hanging(monkeypatch):
    """Every name onto one identifier. An unbounded loop here never returns.

    This is not hypothetical: the first version of this test hung the whole suite.
    """
    monkeypatch.setattr(L, "sample_uid_for", lambda doi, name: "S00000001")
    used = {"S00000001": "already taken"}
    with pytest.raises(ValueError, match="could not find a free identifier"):
        L.unique_uid("10.1007/x", "A", used)


def test_asking_twice_for_one_name_returns_the_same_id():
    used = {}
    assert L.unique_uid("10.1007/x", "A", used) == L.unique_uid("10.1007/x", "A", used)


def test_build_refuses_to_merge_two_materials(monkeypatch):
    """The last line of defence: a clash raises rather than corrupting the data."""
    monkeypatch.setattr(L, "unique_uid", lambda doi, name, used: "S00000001")
    with pytest.raises(ValueError, match="share the identifier"):
        L.build({"samples": [{"sample_name": "A"}, {"sample_name": "B"}],
                 "records": []}, "10.1007/x", None)


# --- End to end -------------------------------------------------------------

def test_two_loads_of_the_same_data_produce_the_same_ids():
    data = {"samples": [{"sample_name": "R-HDPE 1"}, {"sample_name": "R-HDPE 2"}],
            "records": [{"sample_id": "R-HDPE 1", "property": "density",
                         "value": "0,96"}]}
    _, s1, r1 = L.build(data, "10.1007/x", None)
    _, s2, r2 = L.build(data, "10.1007/x", None)
    assert [s.sample_uid for s in s1] == [s.sample_uid for s in s2]
    assert [r.sample_uid for r in r1] == [r.sample_uid for r in r2]


DATASET = ROOT / "dataset" / "hdpe_property_records.csv"


@pytest.mark.skipif(not DATASET.exists(), reason="dataset not built")
def test_no_identifier_in_the_delivered_dataset_covers_two_materials():
    import csv
    import collections

    with DATASET.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_id = collections.defaultdict(set)
    for r in rows:
        by_id[r["sample_id"]].add((r["doi"], r["sample_name"]))
    clashes = {k: v for k, v in by_id.items() if len(v) > 1}
    assert not clashes, f"{len(clashes)} identifier(s) cover more than one material"
