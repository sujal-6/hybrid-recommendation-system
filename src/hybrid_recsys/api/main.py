"""FastAPI application factory.

Run with::

    uvicorn hybrid_recsys.api.main:app --reload --host 127.0.0.1 --port 8000

The data and recommendation routes are served under ``/v1``. The original unversioned
paths (``/recommend``, ``/users``, ``/opportunities``, ``/interactions``, ``/reload``)
keep working but are hidden from the generated docs.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI

from hybrid_recsys.api.errors import RequestIdMiddleware, register_error_handlers
from hybrid_recsys.api.routers import admin, health, ingest, recommend
from hybrid_recsys.config import Settings, get_settings
from hybrid_recsys.exceptions import NoOpportunitiesError
from hybrid_recsys.logging_config import configure_logging, get_logger
from hybrid_recsys.services.recommendation import RecommendationService

logger = get_logger(__name__)

API_VERSION_PREFIX = "/v1"

DESCRIPTION = """
Hybrid recommender for jobs, internships, courses, grants, events and freelance gigs.

* Versioned routes live under `/v1`. The original unversioned paths still work.
* Write endpoints (`/users`, `/opportunities`, `/interactions`, `/reload`) require an
  `X-API-Key` header when the server is started with `HYBRID_RECSYS_API_KEY` set.
* After changing data, call `POST /v1/reload` so recommendations reflect it.
"""


def _package_version() -> str:
    try:
        return version("hybrid-recsys")
    except PackageNotFoundError:
        return "0.2.0"


def _warm_up(service: RecommendationService) -> None:
    """Build the models at start-up so ``/readyz`` is accurate from the first request.

    An empty catalogue is not fatal: the API starts, ``/readyz`` reports 503, and the
    models are built after opportunities are added and ``POST /reload`` is called.
    """
    try:
        service.reload()
    except NoOpportunitiesError:
        logger.warning("No opportunities in the database yet; add some, then call POST /reload.")


def create_app(
    settings: Settings | None = None,
    service: RecommendationService | None = None,
) -> FastAPI:
    """Build the application. Pass ``service`` to run against an existing service (tests)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level, json_format=settings.log_json)
        if not isinstance(getattr(app.state, "service", None), RecommendationService):
            app.state.service = RecommendationService.from_settings(settings)
        _warm_up(app.state.service)
        yield

    app = FastAPI(
        title="Opportunity Recommendation API",
        version=_package_version(),
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.state.settings = settings
    if service is not None:
        app.state.service = service

    app.add_middleware(RequestIdMiddleware)
    register_error_handlers(app)

    app.include_router(health.router)
    for router in (recommend.router, ingest.router, admin.router):
        app.include_router(router, prefix=API_VERSION_PREFIX)
        app.include_router(router, include_in_schema=False)  # original unversioned paths
    return app


app = create_app()
