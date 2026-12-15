"""The exported file has to carry the thing the project promises.

Two faults found by opening the delivered spreadsheet and reading it as a chemist
would, rather than by testing the code that writes it.

  * The trust decision was not in it. The file had `verdict`, which is the *human's*
    verdict and is empty until someone reviews a row, so all 742 rows arrived
    looking identical and equally trustworthy. The distinction between a value
    confirmed against its printed cell and one waiting for a person — the entire
    guarantee — was invisible to anyone opening the file.

  * 31 rows had no material at all. A record naming a material the roster did not
    list (the roster comes from tables; Gobetti argues about PE 100 without
    tabulating it) failed the join and had its identity blanked — while still
    reading "confirmed", because the trust rules had checked the value and knew
    nothing about a join that happened later. "density, 0,95 ± 0,01" against no
    material is not a usable record.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "scripts"))


# --- The columns ------------------------------------------------------------

def test_status_and_reason_are_exported():
    from backend.routers.export import FIXED_COLUMNS
    assert "status" in FIXED_COLUMNS, "the trust decision is not in the exported file"
    assert "status_reason" in FIXED_COLUMNS, "a flagged row must say why"


def test_status_appears_before_the_measurement():
    """It is a header a reader meets early, not one they scroll to find."""
    from backend.routers.export import FIXED_COLUMNS
    assert FIXED_COLUMNS.index("status") < FIXED_COLUMNS.index("value")


def test_verdict_is_not_mistaken_for_the_status():
    """Both exist and mean different things; keep both, and keep them distinct."""
    from backend.routers.export import FIXED_COLUMNS
    assert "verdict" in FIXED_COLUMNS and "status" in FIXED_COLUMNS


# --- Every record keeps its material ----------------------------------------

def build_with(records, samples):
    import load_from_pipeline as L
    return L.build({"records": records, "samples": samples}, "10.0/x", None)


def test_a_material_named_only_in_a_record_still_gets_a_sample():
    _, samples, records = build_with(
        records=[{"sample_id": "PE 100", "property": "density", "value": "0,95"}],
        samples=[{"sample_name": "R-HDPE 1"}])
    assert all(r.sample_uid for r in records), "a record lost its material"
    names = {s.sample_name for s in samples}
    assert "PE 100" in names
    made = next(s for s in samples if s.sample_name == "PE 100")
    assert "not in the paper's tables" in made.found_by, \
        "a material recovered this way should say so rather than look tabulated"


def test_a_material_in_the_roster_is_not_duplicated():
    _, samples, records = build_with(
        records=[{"sample_id": "R-HDPE 1", "property": "density", "value": "0,96"}],
        samples=[{"sample_name": "R-HDPE 1"}])
    assert [s.sample_name for s in samples] == ["R-HDPE 1"]
    assert records[0].sample_uid == samples[0].sample_uid


def test_two_records_naming_the_same_absent_material_share_one_sample():
    _, samples, records = build_with(
        records=[{"sample_id": "PE 100", "property": "density", "value": "0,95"},
                 {"sample_id": "PE 100", "property": "crystallinity", "value": "59,3"}],
        samples=[])
    assert len({r.sample_uid for r in records}) == 1
    assert len(samples) == 1


def test_an_alias_still_resolves_to_the_roster_entry():
    """The recovery must not pre-empt the alias matching that already worked."""
    _, samples, records = build_with(
        records=[{"sample_id": "rPE-HD", "property": "density", "value": "0,95"}],
        samples=[{"sample_name": "Recycled PE-HD", "aliases": ["rPE-HD"]}])
    assert len(samples) == 1, "an alias was treated as a new material"
    assert records[0].sample_uid == samples[0].sample_uid


def test_a_record_with_no_material_named_is_left_unlinked():
    """Recovering a name that is genuinely absent would be inventing one."""
    _, samples, records = build_with(
        records=[{"property": "density", "value": "0,95"}], samples=[])
    assert records[0].sample_uid == ""
    assert samples == []


# --- The delivered file, as it stands ---------------------------------------

DATASET = ROOT / "dataset" / "hdpe_property_records.csv"


@pytest.mark.skipif(not DATASET.exists(), reason="dataset not built")
def test_the_delivered_dataset_has_no_record_without_a_material():
    import csv
    with DATASET.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    orphans = [r for r in rows if not r["sample_name"].strip()]
    assert not orphans, f"{len(orphans)} delivered rows name no material"


@pytest.mark.skipif(not DATASET.exists(), reason="dataset not built")
def test_every_delivered_row_states_its_status():
    import csv
    with DATASET.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r.get("status", "").strip() for r in rows)
    assert {r["status"] for r in rows} <= {"confirmed", "needs checking"}


@pytest.mark.skipif(not DATASET.exists(), reason="dataset not built")
def test_every_flagged_row_gives_a_reason():
    import csv
    with DATASET.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    silent = [r for r in rows
              if r["status"] == "needs checking" and not r["status_reason"].strip()]
    assert not silent, f"{len(silent)} rows are flagged without saying why"
