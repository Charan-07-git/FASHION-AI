"""Centralized error handling — standardized error responses and handlers."""
from __future__ import annotations

import logging

from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


def error_response(
    code: str,
    message: str,
    details: dict | None = None,
) -> dict:
    """Build a standardized error body.

    Shape:
        {"success": false, "error": {"code", "message", "details"}}
    """
    return {
        "success": False,
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
        },
    }


class AppException(Exception):
    """Base application exception with a machine-readable error code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        code: str = "INTERNAL_ERROR",
        details: dict | None = None,
    ):
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details or {}


class SearchError(AppException):
    """Unrecoverable failure in the search pipeline."""

    def __init__(self, message: str = "Search failed", *, details: dict | None = None):
        super().__init__(message, status_code=500, code="SEARCH_ERROR", details=details)


class ValidationError(AppException):
    """Request payload failed semantic validation."""

    def __init__(self, message: str = "Validation error", *, details: dict | None = None):
        super().__init__(message, status_code=422, code="VALIDATION_ERROR", details=details)


class BadRequestError(AppException):
    """Malformed or unsafe request."""

    def __init__(self, message: str = "Bad request", *, details: dict | None = None):
        super().__init__(message, status_code=400, code="BAD_REQUEST", details=details)


class NotFoundError(AppException):
    """Requested resource does not exist."""

    def __init__(self, message: str = "Not found", *, details: dict | None = None):
        super().__init__(message, status_code=404, code="NOT_FOUND", details=details)


class ForbiddenError(AppException):
    """Request understood but refused (e.g. path traversal)."""

    def __init__(self, message: str = "Forbidden", *, details: dict | None = None):
        super().__init__(message, status_code=403, code="FORBIDDEN", details=details)


class FileTooLargeError(AppException):
    """Uploaded file exceeds the configured size limit."""

    def __init__(self, message: str = "File too large", *, details: dict | None = None):
        super().__init__(message, status_code=413, code="FILE_TOO_LARGE", details=details)


class TooManyItemsError(AppException):
    """Request array exceeds the allowed item limit."""

    def __init__(self, message: str = "Too many items", *, details: dict | None = None):
        super().__init__(message, status_code=422, code="TOO_MANY_ITEMS", details=details)


async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """Application exceptions → standardized error body."""
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(exc.code, exc.message, exc.details),
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Pydantic/FastAPI request validation failures → standardized 422 body."""
    return JSONResponse(
        status_code=422,
        content=error_response(
            "VALIDATION_ERROR",
            "Request validation failed",
            {"errors": jsonable_encoder(exc.errors())},
        ),
    )


# Map well-known HTTP status codes to stable machine-readable codes so
# Starlette-level errors (unknown route, wrong method, ...) stay consistent.
_STATUS_CODE_NAMES = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    429: "TOO_MANY_REQUESTS",
    500: "INTERNAL_ERROR",
    502: "BAD_GATEWAY",
    503: "SERVICE_UNAVAILABLE",
}


def _status_code_name(status_code: int) -> str:
    return _STATUS_CODE_NAMES.get(status_code, f"HTTP_{status_code}")


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Any HTTPException (incl. FastAPI 404/405) → standardized error body."""
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(_status_code_name(exc.status_code), detail),
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Unhandled exception → standardized 500 body (no internals leaked)."""
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content=error_response("INTERNAL_ERROR", "Internal server error"),
    )
