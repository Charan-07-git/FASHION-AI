"""Search endpoints — text, image, multimodal with pagination."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, Query, UploadFile

from app.core.config import settings
from app.core.exceptions import ValidationError
from app.schemas.requests import TextSearchRequest
from app.schemas.responses import SearchResponse
from app.services.search_service import search_service
from app.utils.image_utils import decode_image, enforce_upload_size

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Search"])


@router.post("/search/text", response_model=SearchResponse)
async def search_text(req: TextSearchRequest):
    result = await search_service.search_text(
        text=req.text, top_k=req.top_k, datasets=req.datasets,
        page=req.page, page_size=req.page_size,
    )
    return SearchResponse(**result)


@router.post("/search/image", response_model=SearchResponse)
async def search_image(
    file: UploadFile = File(...),
    top_k: int = Query(settings.default_top_k, ge=1, le=settings.top_k_limit),
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.default_page_size, ge=1, le=settings.max_page_size),
):
    data = file.file.read()
    enforce_upload_size(data, filename=file.filename)
    img = decode_image(data, filename=file.filename)
    result = await search_service.search_image(
        image=img, top_k=top_k, page=page, page_size=page_size,
    )
    return SearchResponse(**result)


@router.post("/search/sketch", response_model=SearchResponse)
async def search_sketch(
    file: UploadFile = File(...),
    top_k: int = Query(settings.default_top_k, ge=1, le=settings.top_k_limit),
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.default_page_size, ge=1, le=settings.max_page_size),
):
    """Search fashion items by a hand-drawn sketch.

    The uploaded sketch is validated and normalised (dark strokes on a white
    background), then embedded with the shared CLIP image encoder and
    retrieved through the existing multi-dataset FAISS pipeline.
    """
    data = file.file.read()
    enforce_upload_size(data, filename=file.filename)
    img = decode_image(data, filename=file.filename)
    result = await search_service.search_sketch(
        sketch=img, top_k=top_k, page=page, page_size=page_size,
    )
    return SearchResponse(**result)


@router.post("/search/multimodal", response_model=SearchResponse)
async def search_multimodal(
    file: UploadFile = File(...),
    text: str = Form(..., min_length=1, max_length=500),
    top_k: int = Form(settings.default_top_k, ge=1, le=settings.top_k_limit),
    text_weight: float = Form(0.5, ge=0.0, le=1.0),
    datasets: Optional[str] = Form(None),
    page: int = Form(1, ge=1),
    page_size: int = Form(settings.default_page_size, ge=1, le=settings.max_page_size),
):
    ds_list = datasets.split(",") if datasets else None
    data = file.file.read()
    enforce_upload_size(data, filename=file.filename)
    img = decode_image(data, filename=file.filename)
    result = await search_service.search_multimodal(
        text=text, image=img, top_k=top_k, datasets=ds_list,
        text_weight=text_weight, page=page, page_size=page_size,
    )
    return SearchResponse(**result)


@router.post("/search/embedding")
async def search_embedding(req: list[float]):
    import numpy as np

    expected_dim = search_service.get_embedding_dim()
    if len(req) != expected_dim:
        raise ValidationError(
            f"Embedding dimension must be {expected_dim}, got {len(req)}",
            details={"reason": "BadDimension", "expected": expected_dim, "got": len(req)},
        )
    emb = np.array(req, dtype=np.float32)
    if not np.all(np.isfinite(emb)):
        raise ValidationError(
            "Embedding must contain only finite values",
            details={"reason": "NonFiniteEmbedding"},
        )
    result = await search_service.search_by_embedding(embedding=emb)
    return result
