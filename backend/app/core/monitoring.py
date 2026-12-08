"""Request timing, structured logging, and GPU monitoring middleware."""
from __future__ import annotations

import json
import logging
import time
from typing import Any

import torch
from fastapi import FastAPI, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.config import settings

logger = logging.getLogger(__name__)


# ── Request Timing Middleware ──────────────────────────────────────────────

class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Logs request method, path, status, duration, and warns on slow requests."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        extra = {
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": round(elapsed_ms, 2),
        }

        if elapsed_ms > settings.slow_request_ms:
            logger.warning("SLOW_REQUEST", extra={**extra, "duration_ms": elapsed_ms})
        elif response.status_code >= 500:
            logger.error("SERVER_ERROR", extra=extra)
        elif elapsed_ms > 100:
            logger.info("REQUEST", extra=extra)

        response.headers["X-Request-Time-Ms"] = str(round(elapsed_ms, 1))
        return response


# ── Structured JSON Logging ───────────────────────────────────────────────

class JSONFormatter(logging.Formatter):
    """Outputs log records as newline-delimited JSON."""

    def format(self, record: logging.LogRecord) -> str:
        obj: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0]:
            obj["exception"] = self.formatException(record.exc_info)
        extra = getattr(record, "extra", {})
        if extra:
            obj["extra"] = extra
        return json.dumps(obj, default=str)


def setup_monitoring(app: FastAPI) -> None:
    """Attach monitoring middleware and structured logging."""
    app.add_middleware(RequestTimingMiddleware)

    if settings.log_format == "json":
        for handler in logging.getLogger().handlers:
            handler.setFormatter(JSONFormatter())

    logger.info("Monitoring initialised: log_format=%s, slow_request_ms=%d",
                settings.log_format, settings.slow_request_ms)


# ── GPU Stats ──────────────────────────────────────────────────────────────

def get_gpu_stats() -> dict[str, Any]:
    """Return GPU availability, name, and memory stats."""
    if not torch.cuda.is_available():
        return {"available": False}

    try:
        device_count = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory
        used = total - torch.cuda.memory_reserved(0)

        return {
            "available": True,
            "device_count": device_count,
            "name": name,
            "memory_total_mb": total // (1024 * 1024),
            "memory_used_mb": used // (1024 * 1024),
            "memory_free_mb": (total - used) // (1024 * 1024),
        }
    except Exception as e:
        logger.warning("Failed to query GPU stats: %s", e)
        return {"available": False}
