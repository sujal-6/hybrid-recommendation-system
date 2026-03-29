"""Liveness and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Response

from hybrid_recsys.api.dependencies import ServiceDep
from hybrid_recsys.api.schemas import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/", response_model=HealthResponse, summary="Health check")
def health() -> HealthResponse:
    """Original health endpoint, kept for existing clients."""
    return HealthResponse()


@router.get("/healthz", response_model=HealthResponse, summary="Liveness probe")
def liveness() -> HealthResponse:
    """The process is up and able to answer requests."""
    return HealthResponse()


@router.get(
    "/readyz",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse, "description": "Models are not built yet."}},
    summary="Readiness probe",
)
def readiness(service: ServiceDep, response: Response) -> ReadyResponse:
    """200 once the recommendation models are built; 503 before that.

    ``stale`` is true when data was written after the models were built; call
    ``POST /reload`` to pick those changes up.
    """
    status = service.status()
    if not status.ready:
        response.status_code = 503
    return ReadyResponse(
        ready=status.ready,
        stale=status.stale,
        built_at=status.built_at,
        opportunities=status.opportunities,
        interactions=status.interactions,
    )
