"""The single place where an opportunity is turned into text for vectorisation.

Serving, offline evaluation and the vectoriser benchmark must all build item text
the same way. Having three copies is what let the offline metrics drift away from
what the API actually serves.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from hybrid_recsys.domain.models import Opportunity


def _clean(value: object) -> str:
    """Return ``value`` as stripped text; ``None`` and NaN become an empty string."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _clean_items(items: Iterable[object]) -> tuple[str, ...]:
    return tuple(text for text in (_clean(item) for item in items) if text)


def parse_skills(raw: object) -> tuple[str, ...]:
    """Normalise a skills value to a tuple of strings.

    Accepts a JSON-encoded list (as stored in SQLite), an already-parsed list or
    tuple, or a plain string. A string that is not valid JSON is kept whole as a
    single entry rather than discarded.
    """
    if raw is None:
        return ()
    if isinstance(raw, list | tuple):
        return _clean_items(raw)

    text = _clean(raw)
    if not text:
        return ()
    try:
        parsed = json.loads(text)
    except ValueError:
        return (text,)
    if parsed is None:
        return ()
    if isinstance(parsed, list):
        return _clean_items(parsed)
    return _clean_items([parsed])


def opportunity_from_record(record: Mapping[str, Any]) -> Opportunity:
    """Build an :class:`Opportunity` from a database row or DataFrame record."""
    raw_skills = record.get("skills_required_json")
    if raw_skills is None:
        raw_skills = record.get("skills_required")
    return Opportunity(
        opportunity_id=int(record["opportunity_id"]),
        title=_clean(record.get("title")),
        description=_clean(record.get("description")),
        skills_required=parse_skills(raw_skills),
        category=_clean(record.get("category")),
        location=_clean(record.get("location")),
        opportunity_type=_clean(record.get("opportunity_type")),
    )


def build_item_text(opportunity: Opportunity) -> str:
    """Concatenate the searchable fields of an opportunity, in a fixed order."""
    parts = (
        opportunity.title,
        opportunity.description,
        " ".join(opportunity.skills_required),
        opportunity.category,
        opportunity.location,
        opportunity.opportunity_type,
    )
    return " ".join(part.strip() for part in parts if part and part.strip())


def build_item_texts(opportunities: Iterable[Opportunity]) -> list[str]:
    """Build item text for many opportunities, preserving order."""
    return [build_item_text(opportunity) for opportunity in opportunities]


def build_item_texts_from_records(records: Iterable[Mapping[str, Any]]) -> list[str]:
    """Build item text straight from DB rows or ``DataFrame.to_dict("records")``."""
    return build_item_texts(opportunity_from_record(record) for record in records)
