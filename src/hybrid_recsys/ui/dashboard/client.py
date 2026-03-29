"""HTTP client for the recommendation API, kept free of Streamlit so it can be tested."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

import requests

from hybrid_recsys.config import Settings

API_PREFIX = "/v1"


class ApiError(Exception):
    """The API answered with an error status."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"API error {status_code}: {detail}")


class ApiConnectionError(Exception):
    """The API could not be reached, or did not answer in time."""


@dataclass(frozen=True, slots=True)
class RecommendationItem:
    opportunity_id: int
    title: str
    description: str
    score: float | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class ReadyStatus:
    ready: bool
    stale: bool
    opportunities: int
    interactions: int


def _error_detail(response: requests.Response) -> str:
    """Turn an error response into one readable line."""
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return response.text.strip()[:300] or response.reason or "Unknown error."
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):  # FastAPI request-validation errors
        parts = []
        for error in detail:
            location = ".".join(str(part) for part in error.get("loc", ())[1:])
            message = str(error.get("msg", "invalid value"))
            parts.append(f"{location}: {message}" if location else message)
        return "; ".join(parts) or "Invalid request."
    return str(detail)


class ApiClient:
    """Thin wrapper around the API's JSON endpoints."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 10.0,
        api_key: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = session or requests.Session()
        if api_key:
            self._session.headers["X-API-Key"] = api_key

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        api_key = settings.api_key.get_secret_value() if settings.api_key else None
        return cls(settings.api_base_url, timeout=settings.api_timeout_seconds, api_key=api_key)

    # --- endpoints -----------------------------------------------------------
    def recommend(
        self,
        *,
        query: str | None,
        user_id: int | None,
        k: int,
        alpha: float,
        include_reasons: bool,
    ) -> list[RecommendationItem]:
        payload = {
            "query": query,
            "user_id": user_id,
            "k": k,
            "alpha": alpha,
            "include_reasons": include_reasons,
        }
        body = self._request("POST", f"{API_PREFIX}/recommend", json=payload).json()
        return [
            RecommendationItem(
                opportunity_id=int(item["opportunity_id"]),
                title=str(item["title"]),
                description=str(item["description"]),
                score=item.get("score"),
                reason=item.get("reason"),
            )
            for item in body["results"]
        ]

    def create_opportunity(
        self,
        *,
        opportunity_id: int,
        title: str,
        description: str,
        skills_required: list[str],
        category: str,
        location: str,
        opportunity_type: str,
    ) -> None:
        self._request(
            "POST",
            f"{API_PREFIX}/opportunities",
            json={
                "opportunity_id": opportunity_id,
                "title": title,
                "description": description,
                "skills_required": skills_required,
                "category": category,
                "location": location,
                "opportunity_type": opportunity_type,
            },
        )

    def create_user(
        self,
        *,
        user_id: int,
        profile_text: str,
        skills: list[str],
        interests: list[str],
        experience: str,
    ) -> None:
        self._request(
            "POST",
            f"{API_PREFIX}/users",
            json={
                "user_id": user_id,
                "profile_text": profile_text,
                "skills": skills,
                "interests": interests,
                "experience": experience,
            },
        )

    def record_interaction(
        self, *, user_id: int, opportunity_id: int, event_type: str, weight: float
    ) -> None:
        self._request(
            "POST",
            f"{API_PREFIX}/interactions",
            json={
                "user_id": user_id,
                "opportunity_id": opportunity_id,
                "event_type": event_type,
                "weight": weight,
            },
        )

    def reload(self) -> int:
        """Rebuild the models; returns the number of opportunities they were built from."""
        body = self._request("POST", f"{API_PREFIX}/reload").json()
        return int(body["opportunities"])

    def readiness(self) -> ReadyStatus:
        """Model status. A 503 (not built yet) is a normal answer here, not an error."""
        response = self._send("GET", "/readyz")
        if response.status_code not in (200, 503):
            raise ApiError(response.status_code, _error_detail(response))
        body = response.json()
        return ReadyStatus(
            ready=bool(body["ready"]),
            stale=bool(body["stale"]),
            opportunities=int(body.get("opportunities", 0)),
            interactions=int(body.get("interactions", 0)),
        )

    # --- plumbing ------------------------------------------------------------
    def _send(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        try:
            return self._session.request(
                method, f"{self.base_url}{path}", timeout=self.timeout, **kwargs
            )
        except requests.Timeout as exc:
            raise ApiConnectionError(
                f"The API at {self.base_url} did not answer within {self.timeout:g} seconds."
            ) from exc
        except requests.ConnectionError as exc:
            raise ApiConnectionError(
                f"Cannot connect to the API at {self.base_url}. Is the server running?"
            ) from exc

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        response = self._send(method, path, **kwargs)
        if not response.ok:
            raise ApiError(response.status_code, _error_detail(response))
        return response
