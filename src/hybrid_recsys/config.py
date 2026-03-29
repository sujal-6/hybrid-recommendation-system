"""Application settings, loaded from environment variables and an optional ``.env`` file.

Every setting can be overridden with a ``HYBRID_RECSYS_`` prefixed variable, for
example ``HYBRID_RECSYS_DB_PATH=/var/lib/recsys/app.db``. Relative paths given
through the environment are resolved against the current working directory;
the *defaults* are anchored to the project's ``data/`` directory instead, so the
application no longer depends on where it is launched from.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _default_data_dir() -> Path:
    """Return ``<repo>/data`` for a source checkout, else ``<cwd>/data``."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate / "data"
    return Path.cwd() / "data"


class Settings(BaseSettings):
    """Typed, validated configuration for the API, the dashboard and the CLIs."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RECSYS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- storage -----------------------------------------------------------
    data_dir: Path = Field(default_factory=_default_data_dir)
    db_path: Path | None = None
    opportunities_csv: Path | None = None
    interactions_csv: Path | None = None
    seed_on_startup: bool = True

    # --- logging -----------------------------------------------------------
    log_level: LogLevel = "INFO"
    log_json: bool = False

    # --- API / dashboard ---------------------------------------------------
    api_base_url: str = "http://127.0.0.1:8000"
    api_timeout_seconds: float = Field(default=10.0, gt=0)
    api_key: SecretStr | None = None

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalise_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("api_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @staticmethod
    def _resolve(path: Path) -> Path:
        return path.expanduser().resolve()

    @property
    def database_path(self) -> Path:
        """Absolute path of the SQLite database file."""
        return self._resolve(self.db_path or self.data_dir / "app.db")

    @property
    def opportunities_csv_path(self) -> Path:
        """Absolute path of the CSV used to seed an empty opportunities table."""
        return self._resolve(
            self.opportunities_csv or self.data_dir / "samples" / "opportunities.csv"
        )

    @property
    def interactions_csv_path(self) -> Path:
        """Absolute path of the CSV used to seed an empty interactions table."""
        return self._resolve(
            self.interactions_csv or self.data_dir / "samples" / "interactions.csv"
        )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings. Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
