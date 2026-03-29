"""Endpoints that write data. Protected by the API key when one is configured."""

from __future__ import annotations

from fastapi import APIRouter

from hybrid_recsys.api.dependencies import ApiKeyDep, ServiceDep
from hybrid_recsys.api.schemas import (
    ErrorResponse,
    InteractionCreate,
    InteractionCreated,
    OpportunityCreate,
    OpportunityCreated,
    UserCreate,
    UserCreated,
)

router = APIRouter(
    tags=["data"],
    dependencies=[ApiKeyDep],
    responses={401: {"model": ErrorResponse, "description": "Invalid or missing API key."}},
)


@router.post("/users", response_model=UserCreated, summary="Create or update a user")
def create_user(payload: UserCreate, service: ServiceDep) -> UserCreated:
    service.upsert_user(payload.to_domain())
    return UserCreated(user_id=payload.user_id)


@router.post(
    "/opportunities",
    response_model=OpportunityCreated,
    summary="Create or update an opportunity",
)
def create_opportunity(payload: OpportunityCreate, service: ServiceDep) -> OpportunityCreated:
    service.upsert_opportunity(payload.to_domain())
    return OpportunityCreated(opportunity_id=payload.opportunity_id)


@router.post(
    "/interactions",
    response_model=InteractionCreated,
    responses={404: {"model": ErrorResponse, "description": "Unknown opportunity."}},
    summary="Record a user-opportunity interaction",
)
def create_interaction(payload: InteractionCreate, service: ServiceDep) -> InteractionCreated:
    service.record_interaction(payload.to_domain())
    return InteractionCreated()
