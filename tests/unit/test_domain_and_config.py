"""Domain models, the shared text builder, settings, logging and exceptions."""

from __future__ import annotations

import io
import json
import logging
import math
from pathlib import Path

import pytest

from hybrid_recsys.config import Settings, get_settings
from hybrid_recsys.domain import (
    EventType,
    Interaction,
    Opportunity,
    RecommendationReason,
    ScoredItem,
    UserProfile,
    build_item_text,
    build_item_texts_from_records,
    opportunity_from_record,
    parse_skills,
)
from hybrid_recsys.exceptions import InvalidInputError, NotFoundError, RecsysError
from hybrid_recsys.logging_config import configure_logging, get_logger, request_id_var


# --- skills and item text ------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ()),
        ("", ()),
        ("null", ()),
        (float("nan"), ()),
        ('["python", "sql"]', ("python", "sql")),
        ("python, sql", ("python, sql",)),  # not JSON: kept whole
        ('"abc"', ("abc",)),
        (["a", " ", None, "b"], ("a", "b")),
        (("x", "y"), ("x", "y")),
    ],
)
def test_parse_skills(raw: object, expected: tuple[str, ...]) -> None:
    assert parse_skills(raw) == expected


def test_item_text_has_fixed_field_order_and_skips_blanks() -> None:
    opportunity = Opportunity(
        1, "ML Engineer", "build models", ("python", "pytorch"), "Tech", "", "job"
    )
    assert build_item_text(opportunity) == "ML Engineer build models python pytorch Tech job"


def test_record_and_object_paths_build_identical_text() -> None:
    record = {
        "opportunity_id": "7",
        "title": "Analyst",
        "description": "sql dashboards",
        "skills_required_json": '["sql", "excel"]',
        "category": "Analytics",
        "location": float("nan"),
        "opportunity_type": "job",
    }
    assert opportunity_from_record(record).opportunity_id == 7
    assert build_item_texts_from_records([record]) == [
        "Analyst sql dashboards sql excel Analytics job"
    ]


# --- models ------------------------------------------------------------------------
@pytest.mark.parametrize("weight", [0, -1, math.nan, math.inf])
def test_interaction_rejects_non_positive_or_non_finite_weight(weight: float) -> None:
    with pytest.raises(InvalidInputError):
        Interaction(1, 2, weight=weight)


def test_interaction_defaults_and_immutability() -> None:
    interaction = Interaction(1, 2)
    assert interaction.event_type is EventType.IMPLICIT
    assert interaction.weight == 1.0
    with pytest.raises(AttributeError):
        interaction.weight = 5.0  # type: ignore[misc]


def test_reason_values_are_the_public_api_strings() -> None:
    assert RecommendationReason.POPULAR == "Popular among users"
    assert RecommendationReason.HYBRID == "Hybrid"
    assert ScoredItem(1, 0.5, RecommendationReason.CONTENT).reason is RecommendationReason.CONTENT
    assert UserProfile(3).skills == ()


# --- exceptions ---------------------------------------------------------------------
def test_not_found_error_carries_entity_and_identifier() -> None:
    error = NotFoundError("Opportunity", 7)
    assert isinstance(error, RecsysError)
    assert (error.entity, error.identifier) == ("Opportunity", 7)
    assert "7" in str(error)


# --- settings ------------------------------------------------------------------------
def test_default_paths_are_absolute_and_anchored_to_the_data_dir() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.database_path.is_absolute()
    assert settings.database_path.name == "app.db"
    assert settings.opportunities_csv_path.parts[-2:] == ("samples", "opportunities.csv")


def test_environment_overrides_and_normalisation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HYBRID_RECSYS_LOG_LEVEL", "debug")
    monkeypatch.setenv("HYBRID_RECSYS_API_BASE_URL", "http://example:9000/")
    monkeypatch.setenv("HYBRID_RECSYS_DB_PATH", str(tmp_path / "custom.db"))
    monkeypatch.setenv("HYBRID_RECSYS_API_KEY", "s3cret")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.log_level == "DEBUG"
    assert settings.api_base_url == "http://example:9000"
    assert settings.database_path == (tmp_path / "custom.db").resolve()
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "s3cret"
    assert "s3cret" not in repr(settings)


def test_invalid_settings_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RECSYS_LOG_LEVEL", "loud")
    with pytest.raises(ValueError, match="log_level"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


# --- logging -------------------------------------------------------------------------
def test_json_logging_includes_request_id_and_exceptions() -> None:
    configure_logging("INFO", json_format=True)
    stream = io.StringIO()
    logging.getLogger().handlers[0].stream = stream  # type: ignore[attr-defined]

    token = request_id_var.set("trace-1")
    try:
        get_logger("tests").info("hello %s", "world")
        try:
            1 / 0  # noqa: B018
        except ZeroDivisionError:
            get_logger("tests").exception("boom")
    finally:
        request_id_var.reset(token)

    first, second = (json.loads(line) for line in stream.getvalue().splitlines())
    assert first["message"] == "hello world"
    assert first["request_id"] == "trace-1"
    assert second["level"] == "ERROR"
    assert "ZeroDivisionError" in second["exception"]


def test_configure_logging_is_idempotent() -> None:
    configure_logging("INFO")
    configure_logging("INFO")
    assert len(logging.getLogger().handlers) == 1
