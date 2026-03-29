"""Domain models and the shared item-text builder."""

from hybrid_recsys.domain.models import (
    EventType,
    Interaction,
    Opportunity,
    RecommendationReason,
    ScoredItem,
    UserProfile,
)
from hybrid_recsys.domain.text import (
    build_item_text,
    build_item_texts,
    build_item_texts_from_records,
    opportunity_from_record,
    parse_skills,
)

__all__ = [
    "EventType",
    "Interaction",
    "Opportunity",
    "RecommendationReason",
    "ScoredItem",
    "UserProfile",
    "build_item_text",
    "build_item_texts",
    "build_item_texts_from_records",
    "opportunity_from_record",
    "parse_skills",
]
