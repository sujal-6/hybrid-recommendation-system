"""Domain-level exceptions.

Library code raises these; the API layer maps them to HTTP responses. Nothing in
this module knows about HTTP, FastAPI or Streamlit.
"""

from __future__ import annotations


class RecsysError(Exception):
    """Base class for every error raised intentionally by this package."""


class ConfigurationError(RecsysError):
    """Settings are missing or inconsistent."""


class NoOpportunitiesError(RecsysError):
    """The catalogue is empty, so no recommendation model can be built."""

    def __init__(
        self,
        message: str = "No opportunities found. Seed the database or add opportunities first.",
    ) -> None:
        super().__init__(message)


class ModelNotReadyError(RecsysError):
    """Recommendation models have not been built yet."""

    def __init__(self, message: str = "Recommendation models are not loaded yet.") -> None:
        super().__init__(message)


class NotFoundError(RecsysError):
    """A referenced entity (user, opportunity, ...) does not exist."""

    def __init__(self, entity: str, identifier: int | str) -> None:
        self.entity = entity
        self.identifier = identifier
        super().__init__(f"{entity} {identifier!r} was not found.")


class InvalidInputError(RecsysError):
    """Caller-supplied data violates a domain rule."""
