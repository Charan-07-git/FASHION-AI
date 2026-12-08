"""Pydantic response schemas with pagination metadata."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PaginationMeta(BaseModel):
    page: int = 1
    page_size: int = 20
    total_results: int = 0
    total_pages: int = 0
    has_next: bool = False
    has_previous: bool = False


class SearchResultItem(BaseModel):
    item_id: str
    score: float
    dataset: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    items: list[SearchResultItem]
    pagination: PaginationMeta
    query_time_ms: float = 0.0
    query_type: str = ""
    total_results: int = 0
    score_meaning: str = "cosine_similarity"


class DatasetInfo(BaseModel):
    name: str
    items: int
    index_size: int
    categories: int | None = None
    embeddings_loaded: bool = False


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"
    profile: str = "development"
    gpu_available: bool = False
    gpu_name: str = ""
    gpu_memory_total_mb: int = 0
    gpu_memory_used_mb: int = 0
    loaded_datasets: list[str] = Field(default_factory=list)
    cache_stats: dict[str, Any] = Field(default_factory=dict)
    embedding_dim: int = 512
    embedding_model: str = "ViT-B-32"
    faiss_index_type: str = "FlatIP"
    dataset_stats: list[dict[str, Any]] = Field(default_factory=list)


class EmbeddingStatus(BaseModel):
    dataset: str
    embedding_path: str
    shape: list[int] | None = None
    exists: bool = False


class UploadResponse(BaseModel):
    filename: str
    path: str
    size_bytes: int
    image_id: str


class StatsResponse(BaseModel):
    total_items: int = 0
    total_datasets: int = 0
    datasets: list[dict[str, Any]] = Field(default_factory=list)
    embedding_dim: int = 512
    index_type: str = "Flat"
    faiss_index_type: str = "FlatIP"
