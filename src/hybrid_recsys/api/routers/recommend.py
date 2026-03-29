"""Recommendation endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from hybrid_recsys.api.dependencies import ServiceDep
from hybrid_recsys.api.schemas import (
    ErrorResponse,
    OpportunityOut,
    RecommendRequest,
    RecommendResponse,
)

router = APIRouter(tags=["recommendations"])


@router.post(
    "/recommend",
    response_model=RecommendResponse,
    responses={503: {"model": ErrorResponse, "description": "No opportunities to recommend."}},
    summary="Get recommendations",
)
def recommend(req: RecommendRequest, service: ServiceDep) -> RecommendResponse:
    """Recommend opportunities for a user, a free-text query, or both.

    ``alpha`` weights content-based (1.0) against collaborative (0.0) scores. Items
    the user has already interacted with are never returned. With neither a known
    user nor a query, the most popular opportunities are returned.
    """
    recommendations = service.recommend(
        user_id=req.user_id, query=req.query, k=req.k, alpha=req.alpha
    )
    return RecommendResponse(
        results=[
            OpportunityOut.from_recommendation(item, include_reason=req.include_reasons)
            for item in recommendations
        ]
    )
