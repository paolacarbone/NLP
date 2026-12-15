"""API tests, run against a real database.

These used to replace the datastore with an in-memory fake, because the real one
was Google Sheets and touching it meant credentials, network and the risk of
corrupting live data. Since the move to SQLite the real thing is a file, so each
test now gets its own temporary database and exercises the actual query code.

That is a materially stronger test: a fake can agree with a wrong assumption, and
one did — nothing here previously proved that a filter or a JSON round-trip
worked, only that the fake returned what the test expected.

    pytest -q
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import store  # noqa: E402
from backend.main import app  # noqa: E402
from backend.models import Edit, Paper, Record, Sample  # noqa: E402

DOI = "10.1007/x"


def _papers():
    return [Paper(doi=DOI, title="Short-term ESCR methods", authors="Gobetti A.; Ramorino G.",
                  year=2020, journal="J Polym Res", n_pages=13,
                  n_samples=2, n_records=3, n_flagged=1)]


def _samples():
    return [
        Sample(sample_uid=f"{DOI} :: R-HDPE 8", doi=DOI, sample_name="R-HDPE 8",
               metadata={"polymer_type": "HDPE", "composition": "3 wt% LDPE"},
               found_by="ChatGPT, Claude"),
        Sample(sample_uid=f"{DOI} :: PE 100", doi=DOI, sample_name="PE 100",
               metadata={"polymer_type": "HDPE", "source": "virgin"}, found_by="Claude"),
    ]


def _records():
    return [
        # value differs from value_original => was corrected
        Record(record_id="r1", doi=DOI, sample_uid=f"{DOI} :: R-HDPE 8", property="MVR",
               value="0.43", value_original="3.43", unit="cm3/10 min",
               condition="190 C, 5 kg", n_models=2, found_by="ChatGPT, Claude",
               checks={"value_in_source": True}),
        # a failed check => flagged; and already reviewed
        Record(record_id="r2", doi=DOI, sample_uid=f"{DOI} :: PE 100", property="density",
               value="0.95", value_original="0.95", unit="g/cm3", n_models=1,
               found_by="Claude", checks={"value_in_source": False}, verdict="Correct"),
        Record(record_id="r3", doi=DOI, sample_uid=f"{DOI} :: PE 100", property="ESCR",
               value=">1000", value_original=">1000", unit="h", n_models=2, checks={}),
    ]


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fresh database per test, populated with the fixture data above."""
    monkeypatch.setattr(store.settings, "db_path", str(tmp_path / "test.db"))
    store.reset_connection()
    store.connect()

    store.append_papers(_papers())
    store.append_samples(_samples())
    store.append_records(_records())
    # One prior edit, so the history endpoint has something to return.
    store.log_edits([Edit(editor="reviewer", tab="records", row_id="r1",
                          field="value", old_value="3.43", new_value="0.43")])

    yield store
    store.reset_connection()


@pytest.fixture
def client(db):
    return TestClient(app)


# --- main page ------------------------------------------------------------

def test_list_papers(client):
    body = client.get("/api/papers").json()
    assert body["count"] == 1
    assert body["totals"] == {"papers": 1, "samples": 2, "records": 3, "flagged": 1}


def test_paper_detail_includes_everything_for_one_page(client):
    body = client.get(f"/api/papers/{DOI}").json()
    assert body["summary"] == {"samples": 2, "records": 3, "flagged": 1,
                               "corrected": 1, "reviewed": 1, "single_model": 1}
    # metadata columns are discovered from the data, not hard-coded
    assert body["metadata_fields"] == ["composition", "polymer_type", "source"]


def test_unknown_paper_is_404(client):
    assert client.get("/api/papers/10.9999/nope").status_code == 404


# --- filtering the measurements ------------------------------------------

@pytest.mark.parametrize("query,expected", [
    ("flagged=true", 1),
    ("single_model=true", 1),
    ("unreviewed=true", 2),
    (f"doi={DOI}", 3),
])
def test_record_filters(client, query, expected):
    assert client.get(f"/api/records?{query}").json()["count"] == expected


# --- editing --------------------------------------------------------------

def test_patch_record_actually_changes_the_stored_value(client, db):
    """Now checked against the database rather than a captured call. The old
    version asserted that the fake had been asked to write — not that anything
    was written."""
    response = client.patch("/api/records/r1",
                            json={"value": "0.44", "verdict": "Wrong value",
                                  "editor": "reviewer"})
    assert response.status_code == 200
    assert set(response.json()["updated"]) == {"value", "verdict"}

    stored = next(r for r in db.list_records() if r.record_id == "r1")
    assert stored.value == "0.44"
    assert stored.verdict == "Wrong value"
    assert stored.last_edited, "an edit must stamp the time"


def test_the_ai_original_survives_a_correction(client, db):
    """The promise the whole project rests on: a human correction never destroys
    what the AI first said."""
    before = next(r for r in db.list_records() if r.record_id == "r1")
    client.patch("/api/records/r1", json={"value": "9.99", "editor": "reviewer"})
    after = next(r for r in db.list_records() if r.record_id == "r1")

    assert after.value == "9.99"
    assert after.value_original == before.value_original == "3.43"
    assert after.was_corrected()


def test_every_edit_is_written_to_the_audit_trail(client, db):
    client.patch("/api/records/r1", json={"value": "0.44", "editor": "reviewer"})
    trail = [e for e in db.list_edits(row_id="r1") if e.field == "value"]
    latest = trail[-1]
    assert (latest.editor, latest.old_value, latest.new_value) == \
        ("reviewer", "0.43", "0.44")


def test_identity_fields_cannot_be_edited(client):
    # record_id and doi are not in the editable set, so nothing is left to change
    assert client.patch("/api/records/r1", json={"record_id": "hack", "doi": "evil"}).status_code == 400


def test_new_metadata_field_is_accepted(client):
    """Sending an unknown description field adds a column instead of failing."""
    response = client.patch(f"/api/samples/{DOI} :: PE 100",
                            json={"metadata": {"specimen_type": "Type A"}, "editor": "reviewer"})
    assert response.status_code == 200
    assert response.json()["updated"] == ["specimen_type"]


def test_history_returns_audit_trail(client):
    body = client.get("/api/records/r1/history").json()
    assert body["count"] == 1
    assert body["edits"][0]["old_value"] == "3.43"


# --- export ---------------------------------------------------------------

def test_csv_export_is_self_contained(client):
    text = client.get("/api/export.csv").text
    header, *rows = text.strip().split("\n")
    assert len(rows) == 3
    # every row carries provenance and the sample description
    for column in ("doi", "evidence", "location", "value_original", "sample_polymer_type"):
        assert column in header


def test_verified_only_export_filters_to_confirmed_rows(client):
    text = client.get("/api/export.csv?verified_only=true").text
    assert len(text.strip().split("\n")) - 1 == 1


def test_json_export_lists_columns(client):
    body = client.get("/api/export.json").json()
    assert body["count"] == 3
    assert "columns" in body
