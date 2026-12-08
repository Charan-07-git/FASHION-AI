"""FastAPI application entry point with monitoring and production hardening."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import settings
from app.core.logging_config import setup_logging
from app.core.exceptions import (
    AppException,
    app_exception_handler,
    generic_exception_handler,
    http_exception_handler,
    validation_exception_handler,
)
from app.core.middleware import UploadSizeLimitMiddleware
from app.core.monitoring import setup_monitoring, get_gpu_stats
from app.services.search_service import search_service
from app.api.routes import health, datasets, search, recommend, upload, images

setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Fashion AI Backend (profile=%s) ...", settings.profile)
    search_service.initialize()
    gpu = get_gpu_stats()
    logger.info("GPU: %s", gpu.get("name", "N/A") if gpu.get("available") else "None")
    logger.info("Datasets loaded: %s", search_service.loaded_datasets)
    logger.info("Backend ready on %s:%d", settings.host, settings.port)
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Fashion AI — Cross-Modal Retrieval & Recommendation",
    description="Production-grade fashion search and recommendation engine "
                "powered by CLIP + FAISS across DeepFashion2, FashionIQ, and Polyvore.",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Monitoring
setup_monitoring(app)

# Upload size protection — runs before the body is buffered
app.add_middleware(UploadSizeLimitMiddleware)

# Exception handlers — standardized error responses
app.add_exception_handler(AppException, app_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(StarletteHTTPException, http_exception_handler)
app.add_exception_handler(Exception, generic_exception_handler)

# Routes
app.include_router(health.router)
app.include_router(datasets.router)
app.include_router(search.router)
app.include_router(recommend.router)
app.include_router(upload.router)
app.include_router(images.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        workers=settings.workers,
        log_level=settings.log_level.lower(),
    )
