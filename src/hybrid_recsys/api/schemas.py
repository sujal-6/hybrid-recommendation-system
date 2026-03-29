"""Request and response models for the HTTP API.

Field names and response shapes are unchanged from the original API. What is new
is validation: ``k``, ``alpha`` and ``weight`` are bounded, and titles cannot be empty.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from hybrid_recsys.domain.models import (
    EventType,
    Interaction,
    Opportunity,
    UserProfile,
)
from hybrid_recsys.services.recommendation import RecommendedOpportunity


class RecommendRequest(BaseModel):
    query: str | None = Field(default=None, max_length=2000)
    user_id: int | None = None
    k: int = Field(default=5, ge=1, le=50)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    include_reasons: bool = True


class UserCreate(BaseModel):
    user_id: int
    skills: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    experience: str = ""
    profile_text: str = Field(default="", max_length=20000)

    def to_domain(self) -> UserProfile:
        return UserProfile(
            user_id=self.user_id,
            skills=tuple(self.skills),
            interests=tuple(self.interests),
            experience=self.experience,
            profile_text=self.profile_text,
        )


class OpportunityCreate(BaseModel):
    opportunity_id: int
    title: str = Field(min_length=1, max_length=500)
    description: str = Field(max_length=20000)
    skills_required: list[str] = Field(default_factory=list)
    category: str = ""
    location: str = ""
    opportunity_type: str = ""

    def to_domain(self) -> Opportunity:
        return Opportunity(
            opportunity_id=self.opportunity_id,
            title=self.title,
            description=self.description,
            skills_required=tuple(self.skills_required),
            category=self.category,
            location=self.location,
            opportunity_type=self.opportunity_type,
        )


class InteractionCreate(BaseModel):
    user_id: int
    opportunity_id: int
    event_type: EventType = EventType.IMPLICIT
    weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)

    def to_domain(self) -> Interaction:
        return Interaction(
            user_id=self.user_id,
            opportunity_id=self.opportunity_id,
            event_type=self.event_type,
            weight=self.weight,
        )


class OpportunityOut(BaseModel):
    opportunity_id: int
    title: str
    description: str
    score: float | None = None
    reason: str | None = None

    @classmethod
    def from_recommendation(
        cls, recommendation: RecommendedOpportunity, *, include_reason: bool
    ) -> OpportunityOut:
        reason = recommendation.reason
        return cls(
            opportunity_id=recommendation.opportunity.opportunity_id,
            title=recommendation.opportunity.title,
            description=recommendation.opportunity.description,
            score=recommendation.score,
            reason=reason.value if (include_reason and reason is not None) else None,
        )


class RecommendResponse(BaseModel):
    results: list[OpportunityOut]


class HealthResponse(BaseModel):
    status: str = "OK"
    message: str = "Recommender API is running"


class ReadyResponse(BaseModel):
    ready: bool
    stale: bool
    built_at: datetime | None = None
    opportunities: int = 0
    interactions: int = 0


class ReloadResponse(BaseModel):
    status: str = "OK"
    note: str = "Models rebuilt from the current database contents."
    opportunities: int = 0


class UserCreated(BaseModel):
    status: str = "OK"
    user_id: int


class OpportunityCreated(BaseModel):
    status: str = "OK"
    opportunity_id: int
    note: str = "Call POST /reload to include this opportunity in recommendations."


class InteractionCreated(BaseModel):
    status: str = "OK"
    note: str = "Call POST /reload to include this interaction in recommendations."


class ErrorResponse(BaseModel):
    detail: str
