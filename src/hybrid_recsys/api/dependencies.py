"""FastAPI dependencies: access to the service and optional API-key protection."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request

from hybrid_recsys.config import Settings
from hybrid_recsys.exceptions import ModelNotReadyError
from hybrid_recsys.services.recommendation import RecommendationService


def get_service(request: Request) -> RecommendationService:
    """Return the service created at application start-up (stored on ``app.state``)."""
    service = getattr(request.app.state, "service", None)
    if not isinstance(service, RecommendationService):
        raise ModelNotReadyError("The recommendation service is not initialised.")
    return service


def get_app_settings(request: Request) -> Settings:
    """Return the settings the application was created with."""
    settings = getattr(request.app.state, "settings", None)
    if not isinstance(settings, Settings):
        raise ModelNotReadyError("The application settings are not initialised.")
    return settings


ServiceDep = Annotated[RecommendationService, Depends(get_service)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def require_api_key(
    settings: SettingsDep,
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Protect write endpoints when ``HYBRID_RECSYS_API_KEY`` is set; open otherwise."""
    if settings.api_key is None:
        return
    expected = settings.api_key.get_secret_value().encode()
    provided = (x_api_key or "").encode()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


ApiKeyDep = Depends(require_api_key)
