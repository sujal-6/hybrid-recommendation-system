"""Shared fixtures. Tests use the committed sample data and a temporary database."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hybrid_recsys.api.main import create_app
from hybrid_recsys.config import Settings, get_settings
from hybrid_recsys.data.db import Database
from hybrid_recsys.data.seed import seed_from_csv
from hybrid_recsys.services.recommendation import RecommendationService

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test may depend on, or leak, HYBRID_RECSYS_* variables or cached settings."""
    import os

    for name in [n for n in os.environ if n.startswith("HYBRID_RECSYS_")]:
        monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def samples_dir() -> Path:
    return SAMPLES_DIR


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings that point at a throwaway database and the sample CSVs."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path,
        db_path=tmp_path / "test.db",
        opportunities_csv=SAMPLES_DIR / "opportunities.csv",
        interactions_csv=SAMPLES_DIR / "interactions.csv",
    )


@pytest.fixture
def empty_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "empty.db")


@pytest.fixture
def seeded_db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "seeded.db")
    seed_from_csv(
        db,
        opportunities_csv=SAMPLES_DIR / "opportunities.csv",
        interactions_csv=SAMPLES_DIR / "interactions.csv",
    )
    return db


@pytest.fixture
def service(settings: Settings) -> RecommendationService:
    return RecommendationService.from_settings(settings)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """A client for a fully started application (lifespan runs: seed, then build models)."""
    with TestClient(create_app(settings)) as test_client:
        yield test_client
