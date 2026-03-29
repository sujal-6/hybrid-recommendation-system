"""Repositories: the only code that writes SQL for domain objects."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

from hybrid_recsys.data.db import Database
from hybrid_recsys.domain.models import EventType, Interaction, Opportunity, UserProfile
from hybrid_recsys.domain.text import opportunity_from_record, parse_skills
from hybrid_recsys.exceptions import NotFoundError
from hybrid_recsys.logging_config import get_logger

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class OpportunityRepository:
    """Persistence for :class:`Opportunity`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def upsert(self, opportunity: Opportunity) -> None:
        """Insert the opportunity, or update it in place if the ID already exists."""
        self.upsert_many([opportunity])

    def upsert_many(self, opportunities: Iterable[Opportunity]) -> int:
        """Insert or update several opportunities in one transaction."""
        now = _utc_now_iso()
        rows = [
            (
                o.opportunity_id,
                o.title,
                o.description,
                json.dumps(list(o.skills_required)),
                o.category,
                o.location,
                o.opportunity_type,
                now,
            )
            for o in opportunities
        ]
        if not rows:
            return 0
        # ON CONFLICT ... DO UPDATE keeps the row (and the interactions that reference
        # it); INSERT OR REPLACE would delete it first and violate the foreign key.
        with self._db.connection() as conn:
            conn.executemany(
                """
                INSERT INTO opportunities (
                  opportunity_id, title, description, skills_required_json,
                  category, location, opportunity_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(opportunity_id) DO UPDATE SET
                  title=excluded.title,
                  description=excluded.description,
                  skills_required_json=excluded.skills_required_json,
                  category=excluded.category,
                  location=excluded.location,
                  opportunity_type=excluded.opportunity_type
                """,
                rows,
            )
        return len(rows)

    def get(self, opportunity_id: int) -> Opportunity | None:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM opportunities WHERE opportunity_id = ?", (opportunity_id,)
            ).fetchone()
        return opportunity_from_record(dict(row)) if row is not None else None

    def list_all(self) -> list[Opportunity]:
        """Return every opportunity, ordered by ID."""
        with self._db.connection() as conn:
            rows = conn.execute("SELECT * FROM opportunities ORDER BY opportunity_id").fetchall()
        return [opportunity_from_record(dict(row)) for row in rows]

    def ids(self) -> set[int]:
        with self._db.connection() as conn:
            return {int(row[0]) for row in conn.execute("SELECT opportunity_id FROM opportunities")}

    def count(self) -> int:
        with self._db.connection() as conn:
            return int(conn.execute("SELECT COUNT(1) FROM opportunities").fetchone()[0])


class UserRepository:
    """Persistence for :class:`UserProfile`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def upsert(self, profile: UserProfile) -> None:
        """Insert the profile, or replace the stored one for the same user ID."""
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO users (
                  user_id, skills_json, interests_json, experience, profile_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                  skills_json=excluded.skills_json,
                  interests_json=excluded.interests_json,
                  experience=excluded.experience,
                  profile_text=excluded.profile_text
                """,
                (
                    profile.user_id,
                    json.dumps(list(profile.skills)),
                    json.dumps(list(profile.interests)),
                    profile.experience,
                    profile.profile_text,
                    _utc_now_iso(),
                ),
            )

    def get(self, user_id: int) -> UserProfile | None:
        with self._db.connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return self._to_profile(row) if row is not None else None

    def list_all(self) -> list[UserProfile]:
        """Return every user profile, ordered by ID."""
        with self._db.connection() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY user_id").fetchall()
        return [self._to_profile(row) for row in rows]

    def count(self) -> int:
        with self._db.connection() as conn:
            return int(conn.execute("SELECT COUNT(1) FROM users").fetchone()[0])

    @staticmethod
    def _to_profile(row: sqlite3.Row) -> UserProfile:
        return UserProfile(
            user_id=int(row["user_id"]),
            skills=parse_skills(row["skills_json"]),
            interests=parse_skills(row["interests_json"]),
            experience=str(row["experience"] or ""),
            profile_text=str(row["profile_text"] or ""),
        )


class InteractionRepository:
    """Persistence for :class:`Interaction`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def add(self, interaction: Interaction) -> None:
        """Record one interaction; see :meth:`add_many`."""
        self.add_many([interaction])

    def add_many(self, interactions: Sequence[Interaction]) -> int:
        """Record interactions in one transaction, creating unknown users as empty profiles.

        Raises :class:`NotFoundError` (and stores nothing) if any interaction refers to
        an opportunity that does not exist.
        """
        if not interactions:
            return 0
        now = _utc_now_iso()
        with self._db.connection() as conn:
            known = {
                int(row[0]) for row in conn.execute("SELECT opportunity_id FROM opportunities")
            }
            for interaction in interactions:
                if interaction.opportunity_id not in known:
                    raise NotFoundError("Opportunity", interaction.opportunity_id)

            conn.executemany(
                """
                INSERT OR IGNORE INTO users (
                  user_id, skills_json, interests_json, experience, profile_text, created_at
                ) VALUES (?, '[]', '[]', '', '', ?)
                """,
                [(user_id, now) for user_id in sorted({i.user_id for i in interactions})],
            )
            conn.executemany(
                """
                INSERT INTO interactions (user_id, opportunity_id, event_type, weight, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        i.user_id,
                        i.opportunity_id,
                        i.event_type.value,
                        i.weight,
                        i.ts.isoformat() if i.ts is not None else now,
                    )
                    for i in interactions
                ],
            )
        return len(interactions)

    def list_all(self) -> list[Interaction]:
        """Return all stored interactions.

        Rows with a non-positive or non-finite weight (possible in databases written
        by older versions) are skipped with a warning instead of failing the load.
        """
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT user_id, opportunity_id, event_type, weight, ts FROM interactions"
            ).fetchall()

        interactions: list[Interaction] = []
        skipped = 0
        for row in rows:
            weight = float(row["weight"])
            if not math.isfinite(weight) or weight <= 0:
                skipped += 1
                continue
            interactions.append(
                Interaction(
                    user_id=int(row["user_id"]),
                    opportunity_id=int(row["opportunity_id"]),
                    event_type=self._parse_event_type(row["event_type"]),
                    weight=weight,
                    ts=self._parse_ts(row["ts"]),
                )
            )
        if skipped:
            logger.warning("Skipped %d interaction(s) with a non-positive weight.", skipped)
        return interactions

    def count(self) -> int:
        with self._db.connection() as conn:
            return int(conn.execute("SELECT COUNT(1) FROM interactions").fetchone()[0])

    @staticmethod
    def _parse_event_type(value: object) -> EventType:
        try:
            return EventType(str(value))
        except ValueError:
            return EventType.IMPLICIT

    @staticmethod
    def _parse_ts(value: object) -> datetime | None:
        try:
            return datetime.fromisoformat(str(value))
        except ValueError:
            return None
