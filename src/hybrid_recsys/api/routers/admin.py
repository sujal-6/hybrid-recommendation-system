"""Operational endpoints. Protected by the API key when one is configured."""

from __future__ import annotations

from fastapi import APIRouter

from hybrid_recsys.api.dependencies import ApiKeyDep, ServiceDep
from hybrid_recsys.api.schemas import ErrorResponse, ReloadResponse

router = APIRouter(
    tags=["admin"],
    dependencies=[ApiKeyDep],
    responses={401: {"model": ErrorResponse, "description": "Invalid or missing API key."}},
)


@router.post(
    "/reload",
    response_model=ReloadResponse,
    responses={503: {"model": ErrorResponse, "description": "No opportunities to build from."}},
    summary="Rebuild the models from the database",
)
def reload_models(service: ServiceDep) -> ReloadResponse:
    """Rebuild every model now. If the rebuild fails, the previous models keep serving."""
    snapshot = service.reload()
    return ReloadResponse(opportunities=len(snapshot.opportunities))
