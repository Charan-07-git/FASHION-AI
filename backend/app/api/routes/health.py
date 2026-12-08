"""Health check endpoint with GPU and cache stats."""
from __future__ import annotations

import logging

from fastapi import APIRouter
from app.schemas.responses import HealthResponse
from app.services.search_service import search_service
from app.services.cache_service import cache
from app.core.config import settings
from app.core.monitoring import get_gpu_stats

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health():
    gpu = get_gpu_stats()
    loaded = search_service.loaded_datasets
    ds_stats = search_service.get_dataset_stats()
    emb_dim = search_service.get_embedding_dim()
    return HealthResponse(
        status="ok",
        version="0.1.0",
        profile=settings.profile,
        gpu_available=gpu.get("available", False),
        gpu_name=gpu.get("name", ""),
        gpu_memory_total_mb=gpu.get("memory_total_mb", 0),
        gpu_memory_used_mb=gpu.get("memory_used_mb", 0),
        loaded_datasets=loaded,
        cache_stats=cache.stats,
        embedding_dim=emb_dim,
        embedding_model="ViT-B-32",
        faiss_index_type="FlatIP",
        dataset_stats=ds_stats,
    )
