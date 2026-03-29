"""SQLite schema, repositories and CSV seeding."""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hybrid_recsys.data.db import Database
from hybrid_recsys.data.repositories import (
    InteractionRepository,
    OpportunityRepository,
    UserRepository,
)
from hybrid_recsys.data.seed import SeedReport, seed_from_csv
from hybrid_recsys.data.seed import main as seed_main
from hybrid_recsys.domain import EventType, Interaction, Opportunity, UserProfile
from hybrid_recsys.exceptions import InvalidInputError, NotFoundError


# --- database ---------------------------------------------------------------------------
def test_database_creates_missing_parent_directories(tmp_path: Path) -> None:
    db = Database(tmp_path / "nested" / "dir" / "app.db")
    assert db.path.is_file()


def test_connections_enforce_foreign_keys(empty_db: Database) -> None:
    """Regression (D6): SQLite ignores FOREIGN KEY unless the pragma is switched on."""
    with pytest.raises(sqlite3.IntegrityError), empty_db.connection() as conn:
        conn.execute(
            "INSERT INTO interactions (user_id, opportunity_id, event_type, weight, ts)"
            " VALUES (1, 1, 'view', 1, 'x')"
        )


def _fail_inside_a_transaction(db: Database) -> None:
    with db.connection() as conn:
        conn.execute("INSERT INTO users (user_id, created_at) VALUES (500, 'x')")
        raise RuntimeError("boom")


def test_failed_transactions_roll_back_and_connections_are_closed(empty_db: Database) -> None:
    with pytest.raises(RuntimeError):
        _fail_inside_a_transaction(empty_db)
    assert UserRepository(empty_db).get(500) is None

    with empty_db.connection() as conn:
        pass
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_a_database_written_by_the_original_schema_still_opens(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.db"
    raw = sqlite3.connect(legacy)
    raw.executescript(
        """
        CREATE TABLE users (user_id INTEGER PRIMARY KEY, skills_json TEXT, interests_json TEXT,
          experience TEXT, profile_text TEXT, created_at TEXT NOT NULL);
        CREATE TABLE opportunities (opportunity_id INTEGER PRIMARY KEY, title TEXT NOT NULL,
          description TEXT NOT NULL, skills_required_json TEXT, category TEXT, location TEXT,
          opportunity_type TEXT, created_at TEXT NOT NULL);
        CREATE TABLE interactions (interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
          user_id INTEGER NOT NULL, opportunity_id INTEGER NOT NULL, event_type TEXT NOT NULL,
          weight REAL NOT NULL, ts TEXT NOT NULL);
        INSERT INTO opportunities VALUES (1, 'T', 'D', '["a","b"]', 'C', 'L', 'job', '2024');
        """
    )
    raw.commit()
    raw.close()
    assert OpportunityRepository(Database(legacy)).get(1) == Opportunity(
        1, "T", "D", ("a", "b"), "C", "L", "job"
    )


# --- opportunities and users ----------------------------------------------------------------
def test_opportunity_roundtrip_and_listing(empty_db: Database) -> None:
    repo = OpportunityRepository(empty_db)
    first = Opportunity(
        1, "ML Engineer", "build models", ("python", "pytorch"), "Tech", "Remote", "job"
    )
    repo.upsert(first)
    repo.upsert_many([Opportunity(3, "Intern", "python"), Opportunity(2, "Analyst", "sql")])

    assert repo.get(1) == first
    assert repo.get(99) is None
    assert [o.opportunity_id for o in repo.list_all()] == [1, 2, 3]
    assert repo.ids() == {1, 2, 3}
    assert repo.count() == 3
    assert repo.upsert_many([]) == 0


def test_updating_an_opportunity_that_has_interactions_keeps_them(empty_db: Database) -> None:
    """INSERT OR REPLACE would delete the row first and violate the foreign key."""
    opportunities = OpportunityRepository(empty_db)
    opportunities.upsert(Opportunity(1, "Old title", "old"))
    InteractionRepository(empty_db).add(Interaction(10, 1))

    opportunities.upsert(Opportunity(1, "New title", "new", ("rust",)))

    assert opportunities.get(1) == Opportunity(1, "New title", "new", ("rust",))
    assert InteractionRepository(empty_db).count() == 1


def test_user_profiles_are_replaced_on_upsert(empty_db: Database) -> None:
    users = UserRepository(empty_db)
    users.upsert(UserProfile(10, ("python",), ("nlp",), "2y", "likes ml"))
    assert users.get(10) == UserProfile(10, ("python",), ("nlp",), "2y", "likes ml")

    users.upsert(UserProfile(10, profile_text="changed"))
    assert users.get(10) == UserProfile(10, profile_text="changed")
    assert [u.user_id for u in users.list_all()] == [10]
    assert users.count() == 1


# --- interactions -----------------------------------------------------------------------------
@pytest.fixture
def catalogue_db(empty_db: Database) -> Database:
    OpportunityRepository(empty_db).upsert_many(
        [Opportunity(1, "A", "a"), Opportunity(2, "B", "b")]
    )
    return empty_db


def test_adding_an_interaction_creates_the_user_and_keeps_event_details(
    catalogue_db: Database,
) -> None:
    stamp = datetime(2024, 5, 6, 7, 8, 9, tzinfo=UTC)
    interactions = InteractionRepository(catalogue_db)
    interactions.add(Interaction(10, 1, EventType.APPLY, 2.5, stamp))

    assert UserRepository(catalogue_db).get(10) == UserProfile(10)
    assert interactions.list_all() == [Interaction(10, 1, EventType.APPLY, 2.5, stamp)]


def test_an_unknown_opportunity_is_rejected_and_nothing_is_stored(catalogue_db: Database) -> None:
    interactions = InteractionRepository(catalogue_db)
    with pytest.raises(NotFoundError, match="999"):
        interactions.add_many([Interaction(11, 2), Interaction(11, 999)])
    assert interactions.count() == 0
    assert UserRepository(catalogue_db).get(11) is None


def test_rows_from_older_versions_are_tolerated_when_loading(
    catalogue_db: Database, caplog: pytest.LogCaptureFixture
) -> None:
    with catalogue_db.connection() as conn:
        conn.execute("INSERT INTO users (user_id, created_at) VALUES (10, 'x')")
        conn.executemany(
            "INSERT INTO interactions (user_id, opportunity_id, event_type, weight, ts)"
            " VALUES (10, 2, ?, ?, ?)",
            [
                ("weird-event", 2.0, "not-a-date"),
                ("view", 0.0, "2024-01-02T03:04:05+00:00"),
                ("view", -1.0, "x"),
            ],
        )
    with caplog.at_level(logging.WARNING):
        loaded = InteractionRepository(catalogue_db).list_all()

    assert loaded == [Interaction(10, 2, EventType.IMPLICIT, 2.0, None)]
    assert "Skipped 2" in caplog.text


# --- CSV seeding ---------------------------------------------------------------------------
@pytest.fixture
def csv_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "csv"
    folder.mkdir()
    (folder / "opportunities.csv").write_text(
        "\ufeffopportunity_id,title,description,skills_required,category,location,opportunity_type\n"
        '1,ML Eng,models,"python, pytorch",Tech,Remote,job\n'
        '2,Analyst,sql,"[""sql"", ""excel""]",Tech,,job\n',
        encoding="utf-8",
    )
    (folder / "interactions.csv").write_text(
        "user_id,opportunity_id,interaction\n"
        "1,1,1\n"  # kept
        "1,2,0\n"  # zero weight: skipped, no longer coerced to 1.0
        "2,1,2.5\n"  # kept
        "2,99,1\n"  # unknown opportunity: skipped
        "3,2,abc\n"  # unparseable weight: skipped
        "3,1,\n",  # blank weight: defaults to 1
        encoding="utf-8",
    )
    return folder


def test_seeding_keeps_every_csv_column_and_skips_bad_interactions(
    tmp_path: Path, csv_dir: Path
) -> None:
    """Regression (D4): category/skills were dropped and a weight of 0 became 1.0."""
    db = Database(tmp_path / "seed.db")
    report = seed_from_csv(
        db,
        opportunities_csv=csv_dir / "opportunities.csv",
        interactions_csv=csv_dir / "interactions.csv",
    )

    assert report == SeedReport(opportunities_added=2, interactions_added=3, interactions_skipped=3)
    opportunities = OpportunityRepository(db)
    assert opportunities.get(1) == Opportunity(
        1, "ML Eng", "models", ("python", "pytorch"), "Tech", "Remote", "job"
    )
    assert opportunities.get(2) is not None
    assert opportunities.get(2).skills_required == ("sql", "excel")  # type: ignore[union-attr]
    assert sorted(i.weight for i in InteractionRepository(db).list_all()) == [1.0, 1.0, 2.5]


def test_seeding_is_idempotent_and_tolerates_missing_files(tmp_path: Path, csv_dir: Path) -> None:
    db = Database(tmp_path / "seed.db")
    paths = {
        "opportunities_csv": csv_dir / "opportunities.csv",
        "interactions_csv": csv_dir / "interactions.csv",
    }
    seed_from_csv(db, **paths)
    assert seed_from_csv(db, **paths) == SeedReport()

    nothing = Database(tmp_path / "none.db")
    missing = {"opportunities_csv": tmp_path / "no.csv", "interactions_csv": tmp_path / "no2.csv"}
    assert seed_from_csv(nothing, **missing) == SeedReport()


def test_a_malformed_id_names_the_file_and_row(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("opportunity_id,title,description\nx,a,b\n", encoding="utf-8")
    with pytest.raises(InvalidInputError, match=r"bad\.csv, row 2"):
        seed_from_csv(
            Database(tmp_path / "b.db"), opportunities_csv=bad, interactions_csv=tmp_path / "n.csv"
        )


def test_sample_data_seeds_cleanly(seeded_db: Database) -> None:
    assert OpportunityRepository(seeded_db).count() == 20
    assert InteractionRepository(seeded_db).count() == 53
    assert UserRepository(seeded_db).count() == 12


def test_seed_command_reports_success_and_failure(
    tmp_path: Path, csv_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ok = seed_main(
        [
            "--db", str(tmp_path / "cli.db"),
            "--opportunities-csv", str(csv_dir / "opportunities.csv"),
            "--interactions-csv", str(csv_dir / "interactions.csv"),
        ]
    )  # fmt: skip
    assert ok == 0
    assert (
        "Added 2 opportunities and 3 interactions (3 interactions skipped)."
        in capsys.readouterr().out
    )

    bad = tmp_path / "bad.csv"
    bad.write_text("opportunity_id,title,description\nx,a,b\n", encoding="utf-8")
    failed = seed_main(
        [
            "--db", str(tmp_path / "cli2.db"),
            "--opportunities-csv", str(bad),
            "--interactions-csv", str(csv_dir / "interactions.csv"),
        ]
    )  # fmt: skip
    assert failed == 1
