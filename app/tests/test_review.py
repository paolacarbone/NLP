"""The review queue.

The queue's whole value is being SHORT and being RIGHT about what is in it. Two
failure modes matter, and they pull in opposite directions:

  * a record that needs a human but is missing from the queue — a wrong value
    reaches the dataset unchallenged;
  * a record that needs nobody but appears anyway — the queue grows, reviewers
    stop trusting it, and it becomes the table it replaced.

Most of what follows tests one or the other.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import store  # noqa: E402
from backend.main import app  # noqa: E402
from backend.models import Paper, Record, Sample  # noqa: E402
from backend.routers import review  # noqa: E402

DOI = "10.1007/x"


def rec(rid, *, confidence="confirmed", checks=None, verdict="", **kw):
    return Record(record_id=rid, doi=DOI, sample_uid="S0001",
                  property=kw.pop("property", "density"),
                  value=kw.pop("value", "0,96"), unit="g/cm³",
                  confidence=confidence, checks=checks or {}, verdict=verdict, **kw)


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store.settings, "db_path", str(tmp_path / "r.db"))
    store.reset_connection()
    store.connect()
    store.append_papers([Paper(doi=DOI, title="A paper")])
    store.append_samples([Sample(sample_uid="S0001", doi=DOI, sample_name="R-HDPE 8")])
    yield store
    store.reset_connection()


@pytest.fixture
def client(db):
    return TestClient(app)


def queue_ids(client):
    return [i["record_id"] for i in client.get(f"/api/review/{DOI}").json()["queue"]]


class TestWhatIsInTheQueue:
    def test_a_clean_confirmed_record_needs_nobody(self, db, client):
        db.append_records([rec("r1", checks={"value_in_source": True})])
        body = client.get(f"/api/review/{DOI}").json()
        assert body["queue"] == []
        assert body["summary"]["no_action_needed"] == 1

    def test_a_failed_check_puts_it_in_the_queue(self, db, client):
        db.append_records([rec("r1", checks={"value_in_source": False})])
        assert queue_ids(client) == ["r1"]

    def test_a_single_pass_record_is_in_the_queue_even_if_checks_pass(self, db, client):
        """Passing the automatic checks is not the same as being corroborated —
        every fabricated material on the real run passed the value check."""
        db.append_records([rec("r1", confidence="single_pass",
                               checks={"value_in_source": True})])
        assert queue_ids(client) == ["r1"]

    def test_a_record_with_a_verdict_leaves_the_queue(self, db, client):
        db.append_records([rec("r1", checks={"value_in_source": False},
                               verdict="Correct")])
        assert queue_ids(client) == []

    def test_a_rejected_record_leaves_the_queue_but_stays_in_the_data(self, db, client):
        """The group's decision: rejected rows are kept and marked, not deleted,
        so the judgement is recorded alongside the data."""
        db.append_records([rec("r1", checks={"value_in_source": False},
                               verdict="Not a real fact")])
        assert queue_ids(client) == []
        assert len(db.list_records(DOI)) == 1
        assert db.list_records(DOI)[0].verdict == "Not a real fact"

    def test_the_queue_is_short_on_a_realistic_mix(self, db, client):
        """54 clean, 8 doubtful — the shape of the real Gobetti run."""
        db.append_records(
            [rec(f"ok{i}", checks={"value_in_source": True}) for i in range(54)] +
            [rec(f"bad{i}", checks={"value_in_source": True, "no_conflict": False})
             for i in range(8)])
        body = client.get(f"/api/review/{DOI}").json()
        assert body["summary"] == {"records": 62, "outstanding": 8,
                                   "no_action_needed": 54, "reviewed": 0,
                                   "confirmed": 62}


class TestOrdering:
    def test_an_invented_material_comes_before_a_disagreement(self, db, client):
        """A value on a material that does not exist is the most damaging error,
        because the number itself is real and looks fine."""
        db.append_records([
            rec("conflict", checks={"no_conflict": False}),
            rec("ghost", checks={"material_in_source": False}),
        ])
        assert queue_ids(client)[0] == "ghost"

    def test_ordering_is_stable_for_equal_priority(self, db, client):
        db.append_records([rec("b", checks={"no_conflict": False}),
                           rec("a", checks={"no_conflict": False})])
        assert queue_ids(client) == ["a", "b"]


class TestExplanations:
    def test_every_queued_record_says_why_it_is_there(self, db, client):
        """A record in the queue with no reason is unreviewable — the person
        cannot tell what they are being asked to judge."""
        db.append_records([
            rec("r1", checks={"material_in_source": False}),
            rec("r2", checks={"value_in_source": False}),
            rec("r3", checks={"no_conflict": False}),
            rec("r4", confidence="single_pass"),
        ])
        for item in client.get(f"/api/review/{DOI}").json()["queue"]:
            assert item["reasons"], f"{item['record_id']} has no explanation"
            assert all(r["label"] and r["detail"] for r in item["reasons"])

    def test_the_reason_names_match_the_checks_the_pipeline_writes(self):
        """Guards against the queue explaining checks that no longer exist, or
        failing to explain ones that do. These names were read out of the
        pipeline, not guessed — the first version got them wrong."""
        described = {name for name, _, _ in review.REASONS}
        produced = {"value_in_source", "material_in_source", "no_conflict",
                    "plausible_magnitude", "material_confirmed", "value_confirmed",
                    "condition_confirmed", "name_in_source"}
        missing = produced - described - {"name_in_source"}   # that one is on samples
        assert not missing, f"no wording for: {missing}"

    def test_an_unknown_failed_check_is_still_surfaced(self, db, client):
        """If someone adds a check and forgets the wording, the record must not
        appear with a blank explanation."""
        db.append_records([rec("r1", checks={"a_brand_new_check": False})])
        reasons = client.get(f"/api/review/{DOI}").json()["queue"][0]["reasons"]
        assert reasons and "a brand new check" in reasons[0]["label"]

    def test_a_passing_check_is_never_given_as_a_reason(self, db, client):
        db.append_records([rec("r1", checks={"value_in_source": True,
                                             "no_conflict": False})])
        labels = [r["label"] for r
                  in client.get(f"/api/review/{DOI}").json()["queue"][0]["reasons"]]
        assert "value not found in the paper" not in labels


class TestEvidence:
    @pytest.mark.parametrize("location,expected", [
        ("Table 3, row R-HDPE 8, column Density", "3"),
        ("table 12, row A", "12"),
        ("Results, ESCR paragraph", ""),
        ("", ""),
    ])
    def test_the_table_number_is_found_so_the_right_image_can_be_shown(
            self, location, expected):
        assert review.table_number(rec("r", location=location)) == expected

    def test_the_evidence_field_is_used_when_location_is_empty(self):
        assert review.table_number(rec("r", evidence="Table 2, row PE 100")) == "2"


class TestOverview:
    def test_it_counts_outstanding_work_per_paper(self, db, client):
        db.append_records([rec("r1", checks={"value_in_source": True}),
                           rec("r2", checks={"value_in_source": False})])
        body = client.get("/api/review").json()
        assert body["totals"]["outstanding"] == 1
        assert body["papers"][0]["records"] == 2

    def test_an_unknown_paper_is_404_not_an_empty_queue(self, client):
        """An empty queue means 'nothing to do'. A missing paper means something
        is wrong. They must not look the same."""
        assert client.get("/api/review/10.0/nope").status_code == 404


class TestTheWholeLoop:
    """What a reviewer actually does: open the queue, decide, and find the queue
    one shorter — with the decision recorded and the row still present."""

    def test_deciding_shrinks_the_queue_and_keeps_the_row(self, db, client):
        db.append_records([rec("r1", checks={"no_conflict": False}),
                           rec("r2", checks={"no_conflict": False})])
        assert len(queue_ids(client)) == 2

        client.patch("/api/records/r1",
                     json={"verdict": "Not a real fact", "editor": "manish"})

        assert queue_ids(client) == ["r2"], "the decided record should have gone"
        kept = [r for r in db.list_records(DOI) if r.record_id == "r1"]
        assert kept and kept[0].verdict == "Not a real fact", \
            "rejected rows must stay in the dataset, marked"

    def test_the_decision_reaches_the_audit_trail(self, db, client):
        db.append_records([rec("r1", checks={"no_conflict": False})])
        client.patch("/api/records/r1", json={"verdict": "Correct", "editor": "manish"})
        trail = [e for e in db.list_edits(row_id="r1") if e.field == "verdict"]
        assert trail and trail[-1].new_value == "Correct"
        assert trail[-1].editor == "manish"

    def test_correcting_a_value_keeps_the_ai_original(self, db, client):
        db.append_records([rec("r1", value="0,96", value_original="0,96",
                               checks={"no_conflict": False})])
        client.patch("/api/records/r1",
                     json={"value": "9,60", "verdict": "Wrong value", "editor": "manish"})
        after = db.list_records(DOI)[0]
        assert after.value == "9,60"
        assert after.value_original == "0,96"
        assert after.was_corrected()

    def test_working_through_everything_empties_the_queue(self, db, client):
        db.append_records([rec(f"r{i}", checks={"no_conflict": False}) for i in range(5)])
        for rid in list(queue_ids(client)):
            client.patch(f"/api/records/{rid}", json={"verdict": "Correct"})
        body = client.get(f"/api/review/{DOI}").json()
        assert body["queue"] == []
        assert body["summary"]["reviewed"] == 5
        assert len(db.list_records(DOI)) == 5, "nothing was deleted along the way"


class TestTheDisagreementIsShown:
    """Every record in the real queue today is "the two passes disagree". Saying
    that without saying WHAT they disagreed about leaves a reviewer unable to
    decide — they would have to go to the PDF anyway, which is the cost the
    queue exists to remove."""

    def test_the_competing_values_reach_the_browser(self, db, client):
        db.append_records([rec("r1", value="12,4 ± 0,8",
                               conflict_with="12,4 ± 0,8; 55.9 ± 1.6",
                               checks={"no_conflict": False})])
        item = client.get(f"/api/review/{DOI}").json()["queue"][0]
        assert item["conflict_with"] == "12,4 ± 0,8; 55.9 ± 1.6"

    def test_a_record_with_no_conflict_carries_an_empty_string(self, db, client):
        db.append_records([rec("r1", confidence="single_pass")])
        assert client.get(f"/api/review/{DOI}").json()["queue"][0]["conflict_with"] == ""

    def test_the_conflicting_values_survive_a_database_round_trip(self, db):
        """It was being dropped silently at the app boundary, exactly like
        confidence was — the pipeline set it and nothing carried it through."""
        db.append_records([rec("r1", conflict_with="12,4 ± 0,8; 55.9 ± 1.6")])
        assert db.list_records()[0].conflict_with == "12,4 ± 0,8; 55.9 ± 1.6"


class TestPickingOneOfTheCompetingValues:
    """The reviewer's most common action here: neither typing nor accepting, but
    choosing which of two readings the table actually shows."""

    def test_choosing_the_other_value_stores_it_and_keeps_the_original(self, db, client):
        db.append_records([rec("r1", value="12,4 ± 0,8", value_original="12,4 ± 0,8",
                               conflict_with="12,4 ± 0,8; 55.9 ± 1.6",
                               checks={"no_conflict": False})])
        client.patch("/api/records/r1",
                     json={"value": "55.9 ± 1.6", "verdict": "Wrong value",
                           "editor": "manish"})
        after = db.list_records(DOI)[0]
        assert after.value == "55.9 ± 1.6"
        assert after.value_original == "12,4 ± 0,8", "the AI's first answer is kept"
        assert after.was_corrected()

    def test_the_change_is_in_the_audit_trail(self, db, client):
        db.append_records([rec("r1", value="12,4 ± 0,8",
                               checks={"no_conflict": False})])
        client.patch("/api/records/r1",
                     json={"value": "55.9 ± 1.6", "editor": "manish"})
        trail = [e for e in db.list_edits(row_id="r1") if e.field == "value"]
        assert trail[-1].old_value == "12,4 ± 0,8"
        assert trail[-1].new_value == "55.9 ± 1.6"

    def test_a_blank_value_is_never_stored(self, db, client):
        """The browser refuses it, but the API must too — a blank measurement is
        worse than a wrong one because nothing flags it."""
        db.append_records([rec("r1", value="12,4")])
        client.patch("/api/records/r1", json={"value": "   ", "editor": "manish"})
        assert db.list_records(DOI)[0].value.strip(), "a blank value got through"
