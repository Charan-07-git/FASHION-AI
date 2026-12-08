"""
Semantic Search Engine

High-level search interface that ties together:
  - CLIP model (for encoding queries)
  - Multiple FAISS indices (for multi-dataset nearest-neighbour lookup)
  - Metadata (for result enrichment)

Supports:
  - text -> image search
  - image -> image search
  - embedding search
  - multi-dataset search (merge + re-rank)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.config import get_config
from src.models.clip_wrapper import CLIPModelWrapper
from src.indexing.faiss_index import FAISSIndex

logger = logging.getLogger(__name__)


@dataclass
class SearchResultItem:
    item_id: str
    score: float
    dataset: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    items: list[SearchResultItem]
    query_time_ms: float = 0.0
    query_type: str = ""


# ── Pre-configured dataset index roots ────────────────────────────────────
_DATASET_INDEX_ROOTS: dict[str, Path] = {}


def _get_index_roots():
    if not _DATASET_INDEX_ROOTS:
        cfg = get_config()
        _DATASET_INDEX_ROOTS["deepfashion2"] = cfg.paths.index_root
        _DATASET_INDEX_ROOTS["fashioniq"] = cfg.paths.fashioniq_embeddings / "faiss"
        _DATASET_INDEX_ROOTS["polyvore"] = cfg.paths.polyvore_embeddings / "faiss"
    return _DATASET_INDEX_ROOTS


class SemanticSearchEngine:
    """End-to-end semantic retrieval engine across multiple datasets."""

    def __init__(
        self,
        model: CLIPModelWrapper | None = None,
        datasets: list[str] | None = None,
    ):
        cfg = get_config()
        self.model = model or CLIPModelWrapper(
            model_name=cfg.model.clip_model,
            pretrained=cfg.model.clip_pretrained,
            use_fp16=cfg.model.use_fp16,
        )
        self.indices: dict[str, FAISSIndex] = {}
        self._datasets_to_load = datasets or list(_get_index_roots().keys())

    def load_indices(self, datasets: list[str] | None = None):
        """Load FAISS indices for specified datasets (default: all)."""
        roots = _get_index_roots()
        for ds in datasets or self._datasets_to_load:
            if ds not in roots:
                logger.warning("Unknown dataset '%s', skipping", ds)
                continue
            path = roots[ds]
            if not (path / "index.faiss").exists():
                logger.warning("Index not found for '%s' at %s, skipping", ds, path)
                continue
            idx = FAISSIndex()
            idx.load(path)
            self.indices[ds] = idx
            logger.info("Loaded index '%s': %d vectors", ds, idx.size)

    # ── Internal search ────────────────────────────────────────────────────
    def _search_all(
        self, query: np.ndarray, top_k_per_dataset: int, datasets: list[str] | None = None
    ) -> list[SearchResultItem]:
        """Search across all loaded indices and return merged results."""
        sources = datasets or list(self.indices.keys())
        all_items: list[SearchResultItem] = []

        for ds in sources:
            idx = self.indices.get(ds)
            if idx is None:
                continue
            ids, scores, meta = idx.search(query, top_k=top_k_per_dataset)
            for iid, sc, m in zip(ids, scores, meta):
                m = dict(m) if m else {}
                m.pop("dataset", None)
                all_items.append(SearchResultItem(
                    item_id=iid, score=sc, dataset=ds, metadata=m
                ))

        # Sort by score descending
        all_items.sort(key=lambda x: x.score, reverse=True)
        return all_items

    # ── Public search methods ──────────────────────────────────────────────
    def search_by_text(
        self, text: str, top_k: int = 20, datasets: list[str] | None = None
    ) -> SearchResult:
        if not self.indices:
            raise RuntimeError("No indices loaded. Call load_indices() first.")

        t0 = time.perf_counter()
        emb = self.model.encode_text(text)
        items = self._search_all(emb, top_k, datasets)[:top_k]
        elapsed = (time.perf_counter() - t0) * 1000

        return SearchResult(items=items, query_time_ms=elapsed, query_type="text")

    def search_by_image(
        self, image, top_k: int = 20, datasets: list[str] | None = None
    ) -> SearchResult:
        """Search using a PIL Image or numpy array."""
        from PIL import Image
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        if not self.indices:
            raise RuntimeError("No indices loaded. Call load_indices() first.")

        t0 = time.perf_counter()
        emb = self.model.encode_image(image)
        items = self._search_all(emb, top_k, datasets)[:top_k]
        elapsed = (time.perf_counter() - t0) * 1000

        return SearchResult(items=items, query_time_ms=elapsed, query_type="image")

    def search_by_embedding(
        self, embedding: np.ndarray, top_k: int = 20, datasets: list[str] | None = None
    ) -> SearchResult:
        """Search with a pre-computed embedding vector."""
        if not self.indices:
            raise RuntimeError("No indices loaded. Call load_indices() first.")

        t0 = time.perf_counter()
        items = self._search_all(embedding, top_k, datasets)[:top_k]
        elapsed = (time.perf_counter() - t0) * 1000

        return SearchResult(items=items, query_time_ms=elapsed, query_type="embedding")
