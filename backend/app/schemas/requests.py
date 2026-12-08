"""Pydantic request schemas with pagination support."""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.config import settings


class PaginationParams(BaseModel):
    page: int = Field(default=1, ge=1, description="Page number (1-indexed)")
    page_size: int = Field(default=settings.default_page_size, ge=1, le=settings.max_page_size, description="Items per page")

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size

    @property
    def limit(self) -> int:
        return self.page_size


class TextSearchRequest(PaginationParams):
    text: str = Field(..., min_length=1, max_length=500, description="Search query text")
    top_k: int = Field(default=settings.default_top_k, ge=1, le=settings.top_k_limit, description="Number of results from each index")
    datasets: list[str] | None = Field(default=None, description="Filter by datasets")


class ImageSearchRequest(PaginationParams):
    top_k: int = Field(default=settings.default_top_k, ge=1, le=settings.top_k_limit)
    datasets: list[str] | None = None


class MultimodalSearchRequest(PaginationParams):
    text: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=settings.default_top_k, ge=1, le=settings.top_k_limit)
    datasets: list[str] | None = None
    text_weight: float = Field(default=0.5, ge=0.0, le=1.0)


class RecommendRequest(PaginationParams):
    item_id: str = Field(..., description="Seed item ID")
    dataset: str = Field(default="polyvore", description="Dataset to recommend from")
    top_k: int = Field(default=10, ge=1, le=50)
    category: str | None = Field(default=None, description="Filter by category")


class SimilarRequest(PaginationParams):
    item_id: str = Field(..., description="Item to find similar items for")
    dataset: str = Field(default="deepfashion2")
    top_k: int = Field(default=10, ge=1, le=50)
