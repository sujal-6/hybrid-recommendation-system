"""Seed an empty database from CSV files (``hybrid-recsys-seed``)."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hybrid_recsys.config import get_settings
from hybrid_recsys.data.db import Database
from hybrid_recsys.data.repositories import InteractionRepository, OpportunityRepository
from hybrid_recsys.domain.models import EventType, Interaction, Opportunity
from hybrid_recsys.domain.text import parse_skills
from hybrid_recsys.exceptions import InvalidInputError, RecsysError
from hybrid_recsys.logging_config import configure_logging, get_logger

logger = get_logger(__name__)

_SKILL_SEPARATORS = re.compile(r"[,;|]")


@dataclass(frozen=True, slots=True)
class SeedReport:
    """What a seeding run did."""

    opportunities_added: int = 0
    interactions_added: int = 0
    interactions_skipped: int = 0


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV as stripped strings; ``utf-8-sig`` tolerates the BOM Excel adds."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return [
            {(key or "").strip(): (value or "").strip() for key, value in row.items()}
            for row in reader
        ]


def _require_int(row: dict[str, str], column: str, path: Path, line: int) -> int:
    try:
        return int(row[column])
    except (KeyError, ValueError) as exc:
        raise InvalidInputError(f"{path.name}, row {line}: '{column}' must be an integer.") from exc


def _skills_from_csv(value: str) -> tuple[str, ...]:
    """Accept a JSON list, or a plain list separated by commas, semicolons or pipes."""
    skills = parse_skills(value)
    if len(skills) == 1 and not value.lstrip().startswith("["):
        return tuple(part.strip() for part in _SKILL_SEPARATORS.split(skills[0]) if part.strip())
    return skills


def _opportunities_from_csv(path: Path) -> list[Opportunity]:
    opportunities: list[Opportunity] = []
    for line, row in enumerate(_read_rows(path), start=2):
        opportunities.append(
            Opportunity(
                opportunity_id=_require_int(row, "opportunity_id", path, line),
                title=row.get("title", ""),
                description=row.get("description", ""),
                skills_required=_skills_from_csv(
                    row.get("skills_required_json") or row.get("skills_required", "")
                ),
                category=row.get("category", ""),
                location=row.get("location", ""),
                opportunity_type=row.get("opportunity_type", ""),
            )
        )
    return opportunities


def _interactions_from_csv(
    path: Path, known_opportunity_ids: set[int]
) -> tuple[list[Interaction], int]:
    interactions: list[Interaction] = []
    skipped = 0
    for line, row in enumerate(_read_rows(path), start=2):
        user_id = _require_int(row, "user_id", path, line)
        opportunity_id = _require_int(row, "opportunity_id", path, line)

        raw_weight = row.get("weight") or row.get("interaction") or "1"
        try:
            weight = float(raw_weight)
        except ValueError:
            weight = math.nan
        if opportunity_id not in known_opportunity_ids or not math.isfinite(weight) or weight <= 0:
            logger.warning(
                "%s, row %d skipped (unknown opportunity or bad weight).", path.name, line
            )
            skipped += 1
            continue

        try:
            event_type = EventType(row.get("event_type", "") or EventType.IMPLICIT)
        except ValueError:
            event_type = EventType.IMPLICIT
        interactions.append(Interaction(user_id, opportunity_id, event_type, weight))
    return interactions, skipped


def seed_from_csv(
    db: Database,
    *,
    opportunities_csv: Path,
    interactions_csv: Path,
) -> SeedReport:
    """Load the CSVs into any table that is still empty.

    Tables that already contain rows are left alone, so calling this on every start-up
    is safe. Interactions that refer to unknown opportunities, or that have a
    non-positive weight, are skipped and counted rather than silently coerced.
    """
    opportunities = OpportunityRepository(db)
    interactions = InteractionRepository(db)

    opportunities_added = 0
    if opportunities.count() == 0 and opportunities_csv.is_file():
        opportunities_added = opportunities.upsert_many(_opportunities_from_csv(opportunities_csv))

    interactions_added = 0
    skipped = 0
    if interactions.count() == 0 and interactions_csv.is_file():
        rows, skipped = _interactions_from_csv(interactions_csv, opportunities.ids())
        interactions_added = interactions.add_many(rows)

    return SeedReport(opportunities_added, interactions_added, skipped)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point. Defaults come from the application settings."""
    parser = argparse.ArgumentParser(
        prog="hybrid-recsys-seed",
        description="Seed empty database tables from CSV files.",
    )
    parser.add_argument("--db", type=Path, help="SQLite database file.")
    parser.add_argument("--opportunities-csv", type=Path, help="Opportunities CSV.")
    parser.add_argument("--interactions-csv", type=Path, help="Interactions CSV.")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, json_format=settings.log_json)
    try:
        report = seed_from_csv(
            Database(args.db or settings.database_path),
            opportunities_csv=args.opportunities_csv or settings.opportunities_csv_path,
            interactions_csv=args.interactions_csv or settings.interactions_csv_path,
        )
    except RecsysError as exc:
        logger.error("Seeding failed: %s", exc)
        return 1

    print(
        f"Added {report.opportunities_added} opportunities and "
        f"{report.interactions_added} interactions "
        f"({report.interactions_skipped} interactions skipped)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
