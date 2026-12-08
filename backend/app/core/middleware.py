"""Request middleware — reject oversized uploads before the body is buffered."""
from __future__ import annotations

import logging
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.config import settings
from app.core.exceptions import error_response

logger = logging.getLogger(__name__)

# Upload-bearing endpoints. Content-Length is checked before the request body
# is read so large files are rejected without being buffered in memory first.
_UPLOAD_ENDPOINTS = frozenset({"/upload", "/search/image", "/search/multimodal"})


class UploadSizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject uploads whose Content-Length exceeds the configured limit (HTTP 413)."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method == "POST" and request.url.path in _UPLOAD_ENDPOINTS:
            limit_bytes = settings.max_upload_size_mb * 1024 * 1024
            content_length = self._parse_content_length(request.headers.get("content-length"))
            if content_length is not None and content_length > limit_bytes:
                logger.warning(
                    "Rejected oversized upload before reading body (%d bytes > %d limit, path=%s)",
                    content_length, limit_bytes, request.url.path,
                )
                from fastapi.responses import JSONResponse

                return JSONResponse(
                    status_code=413,
                    content=error_response(
                        "FILE_TOO_LARGE",
                        f"Maximum upload size is {settings.max_upload_size_mb}MB",
                        {"size_bytes": content_length, "max_bytes": limit_bytes},
                    ),
                )
        return await call_next(request)

    @staticmethod
    def _parse_content_length(raw: str | None) -> int | None:
        """Parse the Content-Length header; return None when absent/invalid."""
        if not raw:
            return None
        try:
            return int(raw.split(",")[0].strip())
        except (ValueError, AttributeError):
            return None
