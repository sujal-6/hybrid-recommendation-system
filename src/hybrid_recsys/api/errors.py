"""Error handling and request tracing for the API.

Domain exceptions are translated to HTTP responses in one place, and every request
gets an ID that appears in the response headers and in every log line it produces.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hybrid_recsys.exceptions import (
    InvalidInputError,
    ModelNotReadyError,
    NoOpportunitiesError,
    NotFoundError,
    RecsysError,
)
from hybrid_recsys.logging_config import get_logger, request_id_var

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_INTERNAL_ERROR = "Internal server error."

# Most specific first is not required (Starlette walks the MRO), but this reads well.
_STATUS_BY_ERROR: tuple[tuple[type[RecsysError], int], ...] = (
    (NotFoundError, 404),
    (InvalidInputError, 422),
    (NoOpportunitiesError, 503),
    (ModelNotReadyError, 503),
)

ExceptionHandler = Callable[[Request, Exception], Awaitable[Response]]


def _handler_for(status_code: int) -> ExceptionHandler:
    async def handler(request: Request, exc: Exception) -> Response:
        return JSONResponse({"detail": str(exc)}, status_code=status_code)

    return handler


async def _unexpected_domain_error(request: Request, exc: Exception) -> Response:
    """Any other RecsysError (for example a configuration problem): log it, hide details."""
    logger.error("Unhandled domain error: %s", exc, exc_info=exc)
    return JSONResponse({"detail": _INTERNAL_ERROR}, status_code=500)


def register_error_handlers(app: FastAPI) -> None:
    """Map domain exceptions to HTTP status codes."""
    app.add_exception_handler(RecsysError, _unexpected_domain_error)
    for error_type, status_code in _STATUS_BY_ERROR:
        app.add_exception_handler(error_type, _handler_for(status_code))


class RequestIdMiddleware:
    """Pure-ASGI middleware: request IDs, access logging and a last-resort 500 handler."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._incoming_request_id(scope) or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            logger.exception("Unhandled error while serving %s %s", scope["method"], scope["path"])
            if response_started:
                raise
            status_code = 500
            response = JSONResponse(
                {"detail": _INTERNAL_ERROR},
                status_code=500,
                headers={REQUEST_ID_HEADER: request_id},
            )
            await response(scope, receive, send)
        finally:
            logger.info(
                "%s %s -> %d (%.1f ms)",
                scope["method"],
                scope["path"],
                status_code,
                (time.perf_counter() - started) * 1000,
            )
            request_id_var.reset(token)

    @staticmethod
    def _incoming_request_id(scope: Scope) -> str | None:
        """Honour a client-supplied ID only if it is short and log-safe."""
        for name, value in scope["headers"]:
            if name.lower() == REQUEST_ID_HEADER.lower().encode():
                candidate = value.decode("latin-1")
                return candidate if _SAFE_REQUEST_ID.match(candidate) else None
        return None
