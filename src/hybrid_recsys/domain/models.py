"""Plain, immutable domain objects shared by every layer.

These classes hold data only. They have no knowledge of SQLite, pandas, FastAPI
or scikit-learn, which keeps them trivial to construct in tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from hybrid_recsys.exceptions import InvalidInputError


class EventType(StrEnum):
    """Kinds of user-to-opportunity interaction the API accepts."""

    VIEW = "view"
    CLICK = "click"
    SAVE = "save"
    APPLY = "apply"
    IMPLICIT = "implicit"


class RecommendationReason(StrEnum):
    """Why an item was recommended. Values are part of the public API contract."""

    CONTENT = "Content match (text similarity)"
    COLLABORATIVE = "Collaborative match (users like you)"
    HYBRID = "Hybrid"
    POPULAR = "Popular among users"


@dataclass(frozen=True, slots=True)
class Opportunity:
    """A job, internship, course, grant, event or freelance gig."""

    opportunity_id: int
    title: str
    description: str
    skills_required: tuple[str, ...] = ()
    category: str = ""
    location: str = ""
    opportunity_type: str = ""


@dataclass(frozen=True, slots=True)
class UserProfile:
    """What the system knows about a user besides their interactions."""

    user_id: int
    skills: tuple[str, ...] = ()
    interests: tuple[str, ...] = ()
    experience: str = ""
    profile_text: str = ""


@dataclass(frozen=True, slots=True)
class Interaction:
    """A single user-to-opportunity event with a positive implicit-feedback weight."""

    user_id: int
    opportunity_id: int
    event_type: EventType = EventType.IMPLICIT
    weight: float = 1.0
    ts: datetime | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise InvalidInputError(
                f"Interaction weight must be a finite number greater than 0, got {self.weight!r}."
            )


@dataclass(frozen=True, slots=True)
class ScoredItem:
    """A catalogue position (row index in the item matrix) with its score."""

    item_idx: int
    score: float
    reason: RecommendationReason | None = None
