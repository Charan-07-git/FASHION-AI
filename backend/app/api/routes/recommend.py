"""Recommendation and similarity endpoints — outfit intelligence."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Query

from app.core.config import settings
from app.core.exceptions import TooManyItemsError
from app.schemas.requests import RecommendRequest, SimilarRequest
from app.schemas.responses import SearchResponse
from app.services.search_service import search_service
from app.services.recommendation_service import recommendation_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Recommendation"])


def _enforce_item_limit(name: str, items: list[str]) -> None:
    """Reject request arrays that exceed the configured outfit item limit."""
    if len(items) > settings.max_outfit_items:
        raise TooManyItemsError(
            f"Maximum {settings.max_outfit_items} items allowed",
            details={"field": name, "received": len(items), "max": settings.max_outfit_items},
        )


@router.post("/recommend")
async def recommend(req: RecommendRequest):
    recs = await recommendation_service.recommend_compatible(
        item_id=req.item_id, top_k=req.top_k
    )
    total = len(recs)
    offset = (req.page - 1) * req.page_size
    page_items = recs[offset: offset + req.page_size]
    total_pages = max(1, (total + req.page_size - 1) // req.page_size)
    return {
        "items": [
            {"item_id": r["item_id"], "score": r.get("hybrid_score", r["score"]),
             "dataset": "polyvore", "metadata": {"visual_score": r.get("visual_score", 0)}}
            for r in page_items
        ],
        "pagination": {
            "page": req.page, "page_size": req.page_size,
            "total_results": total, "total_pages": total_pages,
            "has_next": req.page < total_pages, "has_previous": req.page > 1,
        },
        "query_time_ms": 0.0,
        "query_type": "recommend",
        "total_results": total,
    }


@router.post("/similar", response_model=SearchResponse)
async def similar(req: SimilarRequest):
    result = await search_service.similar_items(
        item_id=req.item_id, dataset=req.dataset, top_k=req.top_k,
        page=req.page, page_size=req.page_size,
    )
    return SearchResponse(**result)


@router.post("/outfit/similar")
async def outfit_similar(
    outfit_id: str,
    top_k: int = Query(20, ge=1, le=settings.top_k_limit),
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.default_page_size, ge=1, le=settings.max_page_size),
):
    results = await recommendation_service.similar_outfits(outfit_id=outfit_id, top_k=top_k)
    total = len(results)
    offset = (page - 1) * page_size
    page_items = results[offset: offset + page_size]
    total_pages = max(1, (total + page_size - 1) // page_size)
    return {
        "items": page_items,
        "pagination": {
            "page": page, "page_size": page_size,
            "total_results": total, "total_pages": total_pages,
            "has_next": page < total_pages, "has_previous": page > 1,
        },
        "query_type": "outfit_similar",
        "total_results": total,
    }


@router.post("/outfit/compatibility")
async def outfit_compatibility(items: list[str]):
    _enforce_item_limit("items", items)
    result = await recommendation_service.score_compatibility(items)
    return result


@router.post("/outfit/fill-in-the-blank")
async def fill_in_the_blank(question: list[str], answers: list[str]):
    _enforce_item_limit("question", question)
    _enforce_item_limit("answers", answers)
    result = await recommendation_service.fill_in_the_blank(question, answers)
    return result
