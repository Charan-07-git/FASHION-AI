"""Dataset info and stats endpoints with monitoring."""
from __future__ import annotations

import logging

import numpy as np
from fastapi import APIRouter
from app.schemas.responses import DatasetInfo, EmbeddingStatus, StatsResponse
from app.services.search_service import search_service
from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Datasets"])


@router.get("/datasets", response_model=list[DatasetInfo])
async def list_datasets():
    stats = search_service.get_dataset_stats()
    return [
        DatasetInfo(
            name=s["name"],
            items=s["items"],
            index_size=s["items"],
            categories=None,
            embeddings_loaded=True,
        )
        for s in stats
    ]


@router.get("/stats", response_model=StatsResponse)
async def stats():
    ds_stats = search_service.get_dataset_stats()
    total_items = sum(s["items"] for s in ds_stats)
    emb_dim = search_service.get_embedding_dim()
    index_type = ds_stats[0].get("index_type", "Flat") if ds_stats else "Flat"
    return StatsResponse(
        total_items=total_items,
        total_datasets=len(ds_stats),
        datasets=ds_stats,
        embedding_dim=emb_dim,
        index_type=index_type,
        faiss_index_type="FlatIP",
    )


@router.get("/embedding-status", response_model=list[EmbeddingStatus])
async def embedding_status():
    root = settings.resolved_project_root
    paths = [
        ("deepfashion2", root / "embeddings" / "image_embeddings.npy"),
        ("fashioniq", root / "embeddings" / "fashioniq" / "image_embeddings.npy"),
        ("polyvore", root / "embeddings" / "polyvore" / "image_embeddings.npy"),
    ]
    results = []
    for name, p in paths:
        exists = p.exists()
        shape = None
        if exists:
            try:
                arr = np.load(p, mmap_mode="r")
                shape = list(arr.shape)
            except Exception:
                shape = None
        results.append(EmbeddingStatus(
            dataset=name,
            embedding_path=str(p),
            shape=shape,
            exists=exists,
        ))
    return results


@router.get("/cache-stats")
async def cache_stats():
    from app.services.cache_service import cache
    return cache.stats
