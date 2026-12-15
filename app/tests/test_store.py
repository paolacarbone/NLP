"""The SQLite datastore.

Every test here runs against a real database in a temporary directory — there is
no fake, because the whole point of leaving Google Sheets was that the real thing
is now cheap to use.

Three groups of tests, and the reasons are worth stating:

  * round-trip fidelity — what goes in must come out identical, including the
    decimal commas, unicode units and ± signs that a spreadsheet mangles;
  * the audit trail — nothing is silently overwritten, which is the promise the
    project makes to anyone who trusts the dataset;
  * the specific failures Sheets had — re-loading a paper, quota-sized batches,
    and emptying a table. Each one cost real time; none may come back.
"""

import json
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import store  # noqa: E402
from backend.models import Edit, Paper, Record, Sample  # noqa: E402

DOI = "10.1007/s10965-020-02332-w"
OTHER = "10.1000/other"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store.settings, "db_path", str(tmp_path / "t.db"))
    store.reset_connection()
    store.connect()
    yield store
    store.reset_connection()


def paper(doi=DOI, **kw):
    return Paper(doi=doi, title="A paper", authors="Gobetti A.", year=2020, **kw)


def sample(uid="S0001", doi=DOI, **kw):
    return Sample(sample_uid=uid, doi=doi, sample_name="R-HDPE 8", **kw)


def record(rid="r1", doi=DOI, **kw):
    kw.setdefault("value", "0,96 ± 0,01")
    kw.setdefault("value_original", "0,96 ± 0,01")
    kw.setdefault("unit", "g/cm³")
    kw.setdefault("property", "density")
    return Record(record_id=rid, doi=doi, sample_uid="S0001", **kw)


# --- round trips -------------------------------------------------------------

class TestRoundTrip:
    def test_a_paper_comes_back_exactly(self, db):
        db.append_papers([paper(n_samples=11, n_records=62, n_flagged=8)])
        got = db.list_papers()[0]
        assert (got.doi, got.year, got.n_records, got.n_flagged) == (DOI, 2020, 62, 8)

    def test_a_decimal_comma_value_is_not_reinterpreted(self, db):
        """A spreadsheet can turn "0,96" into a date or a number. This is the
        single most important property of the new store."""
        db.append_records([record(value="0,96 ± 0,01")])
        assert db.list_records()[0].value == "0,96 ± 0,01"

    @pytest.mark.parametrize("value", [
        "1.34 x 10^5", "> 1000", "~0.5", "124,5 ± 1,1", "0.43", "-12.5",
        "05", "0000123", "1/2", "2020-01-01", "TRUE", "=SUM(A1:A2)",
    ])
    def test_awkward_values_survive_verbatim(self, db, value):
        """Leading zeros, fractions, dates and formulas are all things a
        spreadsheet silently rewrites."""
        db.append_records([record(value=value)])
        assert db.list_records()[0].value == value

    @pytest.mark.parametrize("unit", ["g/cm³", "cm3/10 min", "°C", "µm", "MPa·s"])
    def test_unicode_units_survive(self, db, unit):
        db.append_records([record(unit=unit)])
        assert db.list_records()[0].unit == unit

    def test_checks_survive_as_a_dictionary(self, db):
        checks = {"value_in_source": True, "material_in_source": False,
                  "outlier": None}
        db.append_records([record(checks=checks)])
        assert db.list_records()[0].checks == checks

    def test_a_record_that_fails_a_check_is_still_flagged_after_a_round_trip(self, db):
        db.append_records([record(checks={"value_in_source": False})])
        assert db.list_records()[0].is_flagged()

    def test_metadata_needs_no_schema_change(self, db):
        """The 'fields are data' rule. Adding a field to the extraction prompt
        must never require a migration."""
        db.append_samples([sample(metadata={"polymer_type": "HDPE",
                                            "copolymer_composition": "2 mol% hexene",
                                            "a_field_invented_today": "yes"})])
        got = db.list_samples()[0].metadata
        assert got["a_field_invented_today"] == "yes"
        assert got["copolymer_composition"] == "2 mol% hexene"

    def test_empty_metadata_values_are_dropped_as_before(self, db):
        """Matches the old reader, so the browser shows the same columns."""
        db.append_samples([sample(metadata={"polymer_type": "HDPE", "source": ""})])
        assert db.list_samples()[0].metadata == {"polymer_type": "HDPE"}

    def test_nothing_is_returned_from_an_empty_database(self, db):
        assert db.list_papers() == [] and db.list_samples() == [] \
            and db.list_records() == []


# --- filtering ---------------------------------------------------------------

class TestFiltering:
    def test_records_can_be_limited_to_one_paper(self, db):
        db.append_records([record("r1", doi=DOI), record("r2", doi=OTHER)])
        assert [r.record_id for r in db.list_records(doi=DOI)] == ["r1"]
        assert len(db.list_records()) == 2

    def test_samples_can_be_limited_to_one_paper(self, db):
        db.append_samples([sample("S1", doi=DOI), sample("S2", doi=OTHER)])
        assert [s.sample_uid for s in db.list_samples(doi=DOI)] == ["S1"]

    def test_get_paper_returns_none_rather_than_raising(self, db):
        assert db.get_paper("10.0/nope") is None


# --- the audit trail ---------------------------------------------------------

class TestNothingIsSilentlyOverwritten:
    def test_an_edit_records_the_previous_value(self, db):
        db.append_records([record(value="0.43")])
        db.update_fields(store.RECORDS, "record_id", "r1", {"value": "0.44"},
                         editor="reviewer")
        trail = db.list_edits(row_id="r1")
        assert len(trail) == 1
        assert (trail[0].old_value, trail[0].new_value) == ("0.43", "0.44")
        assert trail[0].editor == "reviewer"

    def test_setting_a_field_to_its_current_value_is_not_an_edit(self, db):
        db.append_records([record(value="0.43")])
        db.update_fields(store.RECORDS, "record_id", "r1", {"value": "0.43"})
        assert db.list_edits(row_id="r1") == []

    def test_unknown_fields_are_ignored_not_created(self, db):
        db.append_records([record()])
        db.update_fields(store.RECORDS, "record_id", "r1",
                         {"value": "1.0", "not_a_column": "x"})
        assert "not_a_column" not in db.header(store.RECORDS)

    def test_editing_a_missing_row_raises_rather_than_inventing_one(self, db):
        with pytest.raises(KeyError):
            db.update_fields(store.RECORDS, "record_id", "nope", {"value": "1"})
        assert db.list_records() == []

    def test_the_audit_trail_outlives_the_rows_it_describes(self, db):
        """Deleting a paper must not erase the evidence that it was reviewed."""
        db.append_papers([paper()])
        db.append_records([record(value="0.43")])
        db.update_fields(store.RECORDS, "record_id", "r1", {"value": "0.44"})

        db.delete_paper_rows(DOI)

        assert db.list_records() == []
        assert len(db.list_edits(row_id="r1")) == 1, "the history was destroyed"

    def test_a_sql_injection_attempt_in_a_column_name_is_refused(self, db):
        db.append_records([record()])
        with pytest.raises(KeyError):
            db.update_fields(store.RECORDS, "record_id; DROP TABLE records", "r1",
                             {"value": "1"})
        assert db.list_records(), "the table is still there"

    def test_an_unknown_table_is_refused(self, db):
        with pytest.raises(KeyError):
            db.read_rows("records; DROP TABLE papers")


# --- the failures Google Sheets actually had ---------------------------------

class TestTheFailuresThatDroveTheMove:
    def test_reloading_the_only_paper_works(self, db):
        """Sheets refused this outright: 'it is not possible to delete all
        non-frozen rows'. It is the normal development loop."""
        db.append_papers([paper()])
        db.append_samples([sample()])
        db.append_records([record(f"r{i}") for i in range(3)])

        removed = db.delete_paper_rows(DOI)
        assert removed == {"records": 3, "samples": 1, "papers": 1}
        assert db.stats() == {"papers": 0, "samples": 0, "records": 0, "edits": 0}

        db.append_papers([paper()])
        db.append_records([record(f"r{i}") for i in range(3)])
        assert len(db.list_records()) == 3

    def test_a_hundred_records_load_in_one_go(self, db):
        """Sheets needed contiguous-block batching to stay inside a write quota
        of 60 calls a minute. There is no quota here."""
        db.append_records([record(f"r{i:04d}") for i in range(500)])
        assert len(db.list_records()) == 500

    def test_deleting_one_paper_leaves_the_others_untouched(self, db):
        db.append_papers([paper(DOI), paper(OTHER)])
        db.append_records([record("r1", doi=DOI), record("r2", doi=OTHER)])
        db.delete_paper_rows(DOI)
        assert [r.record_id for r in db.list_records()] == ["r2"]
        assert [p.doi for p in db.list_papers()] == [OTHER]

    def test_deleting_a_paper_that_is_not_there_is_harmless(self, db):
        db.append_records([record()])
        assert db.delete_paper_rows("10.0/nope") == \
            {"records": 0, "samples": 0, "papers": 0}
        assert len(db.list_records()) == 1

    def test_loading_the_same_paper_twice_replaces_rather_than_duplicates(self, db):
        db.append_records([record("r1", value="0.43")])
        db.append_records([record("r1", value="0.99")])
        assert len(db.list_records()) == 1
        assert db.list_records()[0].value == "0.99"

    def test_no_credentials_or_network_are_needed(self, db):
        """The store must not import gspread or google-auth. If it ever does,
        the app has quietly reacquired a dependency on the network, and every
        problem listed at the top of store.py comes back with it.

        Checked on the import statements only — the module docstring mentions
        Google deliberately, to explain why it left."""
        import ast
        tree = ast.parse(Path(store.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".")[0])

        assert "gspread" not in imported
        assert not any(name.startswith("google") for name in imported)
        assert "sqlite3" in imported


# --- operational properties ---------------------------------------------------

class TestOperations:
    def test_the_database_is_created_if_the_folder_does_not_exist(self, tmp_path,
                                                                  monkeypatch):
        target = tmp_path / "nested" / "deeper" / "d.db"
        monkeypatch.setattr(store.settings, "db_path", str(target))
        store.reset_connection()
        store.connect()
        assert target.exists()
        store.reset_connection()

    def test_data_survives_reopening_the_file(self, db, tmp_path):
        """It is a file, not a session — the obvious property, worth asserting
        because the previous dataset for this project was lost."""
        db.append_records([record(value="0,96 ± 0,01")])
        db.reset_connection()
        db.connect()
        assert db.list_records()[0].value == "0,96 ± 0,01"

    def test_backup_produces_a_readable_copy(self, db, tmp_path):
        db.append_papers([paper()])
        db.append_records([record()])
        out = db.backup(tmp_path / "backup.db")

        copy = sqlite3.connect(out)
        assert copy.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 1
        assert copy.execute("SELECT doi FROM papers").fetchone()[0] == DOI
        copy.close()

    def test_stats_counts_every_table(self, db):
        db.append_papers([paper()])
        db.append_samples([sample()])
        db.append_records([record("r1"), record("r2")])
        db.log_edits([Edit(tab="records", row_id="r1", field="value")])
        assert db.stats() == {"papers": 1, "samples": 1, "records": 2, "edits": 1}

    def test_two_threads_can_write_at_once(self, db):
        """FastAPI serves from a thread pool, and sqlite3 connections are not
        thread-safe — so the store keeps one per thread. If that broke, this
        raises 'objects created in a thread can only be used in that thread'."""
        errors: list[Exception] = []

        def writer(n):
            try:
                db.append_records([record(f"t{n}-{i}") for i in range(20)])
            except Exception as e:                     # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert len(db.list_records()) == 80

    def test_ensure_columns_is_a_harmless_no_op(self, db):
        """Callers still invoke it; under SQLite there is nothing to do because
        metadata is JSON."""
        before = db.header(store.SAMPLES)
        assert db.ensure_columns(store.SAMPLES, ["a_brand_new_field"]) == before


class TestSchemaChangesReachExistingDatabases:
    """CREATE TABLE IF NOT EXISTS does nothing to a table that already exists, so
    a column added to SCHEMA never reaches a database created earlier. The app
    then fails on the next write with "table records has no column named ...".

    That is exactly what happened the first time a column was added, against a
    database three hours old. These tests are the reason it cannot happen twice.
    """

    def make_old_database(self, path):
        """A database as it was before `confidence` existed."""
        import sqlite3
        conn = sqlite3.connect(path)
        conn.execute("""CREATE TABLE records (
            record_id TEXT PRIMARY KEY, doi TEXT NOT NULL,
            sample_uid TEXT NOT NULL DEFAULT '', property TEXT NOT NULL DEFAULT '',
            property_as_written TEXT NOT NULL DEFAULT '', value TEXT NOT NULL DEFAULT '',
            value_original TEXT NOT NULL DEFAULT '', unit TEXT NOT NULL DEFAULT '',
            condition TEXT NOT NULL DEFAULT '', method TEXT NOT NULL DEFAULT '',
            evidence TEXT NOT NULL DEFAULT '', location TEXT NOT NULL DEFAULT '',
            found_by TEXT NOT NULL DEFAULT '', n_models INTEGER NOT NULL DEFAULT 0,
            checks TEXT NOT NULL DEFAULT '{}', verdict TEXT NOT NULL DEFAULT '',
            note TEXT NOT NULL DEFAULT '', last_edited TEXT NOT NULL DEFAULT '')""")
        conn.execute("INSERT INTO records (record_id, doi, value) VALUES ('old1', ?, '0,96')",
                     (DOI,))
        conn.commit()
        conn.close()

    def test_opening_an_old_database_adds_the_missing_column(self, tmp_path, monkeypatch):
        target = tmp_path / "old.db"
        self.make_old_database(target)
        monkeypatch.setattr(store.settings, "db_path", str(target))
        store.reset_connection()

        conn = store.connect()
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(records)")}
        assert "confidence" in columns
        store.reset_connection()

    def test_writing_to_a_migrated_database_works(self, tmp_path, monkeypatch):
        """The failure was on write, not on open — so the test has to write."""
        target = tmp_path / "old.db"
        self.make_old_database(target)
        monkeypatch.setattr(store.settings, "db_path", str(target))
        store.reset_connection()

        store.append_records([record("new1", confidence="confirmed")])
        got = {r.record_id: r.confidence for r in store.list_records()}
        assert got["new1"] == "confirmed"
        store.reset_connection()

    def test_existing_rows_survive_and_get_a_sane_default(self, tmp_path, monkeypatch):
        target = tmp_path / "old.db"
        self.make_old_database(target)
        monkeypatch.setattr(store.settings, "db_path", str(target))
        store.reset_connection()

        old = next(r for r in store.list_records() if r.record_id == "old1")
        assert old.value == "0,96", "existing data must be untouched"
        assert old.confidence == "", "and get the default, not a crash"
        store.reset_connection()

    def test_migrating_twice_is_harmless(self, tmp_path, monkeypatch):
        target = tmp_path / "old.db"
        self.make_old_database(target)
        monkeypatch.setattr(store.settings, "db_path", str(target))
        store.reset_connection()

        conn = store.connect()
        assert store.migrate(conn) == [], "already up to date, nothing to do"
        store.reset_connection()

    def test_every_column_the_code_expects_really_exists(self, db):
        """The check that would have caught this without anyone thinking of it:
        compare the column list the code writes against the actual table."""
        for table, expected in ((store.RECORDS, store.RECORD_COLUMNS),
                                (store.PAPERS, store.PAPER_COLUMNS)):
            actual = set(db.header(table))
            assert set(expected) <= actual, \
                f"{table} is missing {set(expected) - actual}"
