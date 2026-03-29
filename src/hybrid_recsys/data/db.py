"""SQLite connection handling and schema.

A :class:`Database` creates the schema once, when it is constructed, and hands out
short-lived connections that commit on success, roll back on error and are always
closed. File-backed databases only: every connection to ``":memory:"`` would see
its own empty database.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  user_id INTEGER PRIMARY KEY,
  skills_json TEXT,
  interests_json TEXT,
  experience TEXT,
  profile_text TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS opportunities (
  opportunity_id INTEGER PRIMARY KEY,
  title TEXT NOT NULL,
  description TEXT NOT NULL,
  skills_required_json TEXT,
  category TEXT,
  location TEXT,
  opportunity_type TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interactions (
  interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL,
  opportunity_id INTEGER NOT NULL,
  event_type TEXT NOT NULL,
  weight REAL NOT NULL,
  ts TEXT NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(user_id),
  FOREIGN KEY(opportunity_id) REFERENCES opportunities(opportunity_id)
);

CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions(user_id);
CREATE INDEX IF NOT EXISTS idx_interactions_opportunity ON interactions(opportunity_id);
"""


class Database:
    """A file-backed SQLite database with the application schema applied."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection with foreign keys enforced.

        Commits when the block succeeds, rolls back when it raises, and always
        closes the connection (``with sqlite3.connect(...)`` alone does not).
        """
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()
