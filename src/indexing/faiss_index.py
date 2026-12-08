"""
FAISS Vector Index

Builds and manages a FAISS index for nearest-neighbour retrieval.
Supports both flat and IVF indices, with optional GPU acceleration.
"""
from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

import faiss
import numpy as np

from src.config import get_config

logger = logging.getLogger(__name__)


class FAISSIndex:
    """Wraps a FAISS index with item-id bookkeeping."""

    def __init__(
        self,
        embedding_dim: int | None = None,
        index_type: str | None = None,
        nprobe: int | None = None,
        use_gpu: bool | None = None,
    ):
        cfg = get_config()
        self.embedding_dim = embedding_dim or cfg.model.embedding_dim
        self.index_type = index_type or cfg.faiss.index_type
        self.nprobe = nprobe or cfg.faiss.nprobe
        self.use_gpu = use_gpu if use_gpu is not None else cfg.faiss.use_gpu

        self.index: faiss.Index | None = None
        self.item_ids: list[str] = []
        self.metadata: list[dict] = []

    # ── Build ──────────────────────────────────────────────────────────────
    def build(
        self,
        embeddings: np.ndarray,
        item_ids: list[str],
        metadata: list[dict] | None = None,
    ):
        """Build index from a full embedding matrix.

        Parameters
        ----------
        embeddings : (N, D) float32 — assumed already L2-normalised.
        item_ids : list of N identifiers.
        metadata : optional list of N dicts with category etc.
        """
        assert embeddings.shape[1] == self.embedding_dim, (
            f"Dimension mismatch: expected {self.embedding_dim}, got {embeddings.shape[1]}"
        )
        assert len(item_ids) == embeddings.shape[0]

        n = embeddings.shape[0]
        self.item_ids = list(item_ids)
        self.metadata = metadata if metadata is not None else [{}] * n

        # Ensure unit-normalised for cosine similarity (IP)
        faiss.normalize_L2(embeddings)

        if self.index_type.lower() == "flat":
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.index.add(embeddings)
        else:
            # IVF-based index
            nlist = min(int(np.sqrt(n)), 256)
            nlist = max(nlist, 1)
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist)
            self.index.train(embeddings)
            self.index.add(embeddings)
            self.index.nprobe = self.nprobe

        if self.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

        logger.info("FAISS index built: %d vectors, type=%s", n, self.index_type)

    def add(self, embeddings: np.ndarray, item_ids: list[str], metadata: list[dict] | None = None):
        """Add more vectors to an existing index."""
        if self.index is None:
            self.build(embeddings, item_ids, metadata)
            return
        self.index.add(embeddings)
        self.item_ids.extend(item_ids)
        self.metadata.extend(metadata or [{}] * len(item_ids))

    # ── Search ─────────────────────────────────────────────────────────────
    def search(
        self,
        query: np.ndarray,
        top_k: int = 20,
    ) -> tuple[list[str], list[float], list[dict]]:
        """Nearest-neighbour search.

        Returns (item_ids, scores, metadata) for the top_k results.
        """
        if self.index is None or self.index.ntotal == 0:
            return ([], [], [])

        query = query.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)

        k = min(top_k, self.index.ntotal)
        t0 = time.perf_counter()
        scores, indices = self.index.search(query, k)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        valid = indices[0] >= 0
        idx = indices[0][valid]
        scr = scores[0][valid]

        ids = [self.item_ids[i] for i in idx]
        met = [self.metadata[i] for i in idx]
        scrs = [float(s) for s in scr]

        logger.debug("FAISS search: %d results in %.1f ms", len(ids), elapsed_ms)
        return ids, scrs, met

    # ── Persistence ────────────────────────────────────────────────────────
    def save(self, directory: Path | str):
        """Save index + metadata to *directory*/."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(directory / "index.faiss"))
        with open(directory / "item_ids.pkl", "wb") as f:
            pickle.dump(self.item_ids, f)
        with open(directory / "metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)

        info = {
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type,
            "nprobe": self.nprobe,
            "use_gpu": self.use_gpu,
            "n_vectors": self.index.ntotal,
            "n_items": len(self.item_ids),
        }
        with open(directory / "index_info.json", "w") as f:
            json.dump(info, f, indent=2)

        logger.info("FAISS index saved → %s  (%d vectors)", directory, self.index.ntotal)

    def load(self, directory: Path | str):
        """Load index + metadata from *directory*/."""
        directory = Path(directory)

        self.index = faiss.read_index(str(directory / "index.faiss"))
        with open(directory / "item_ids.pkl", "rb") as f:
            self.item_ids = pickle.load(f)
        with open(directory / "metadata.pkl", "rb") as f:
            self.metadata = pickle.load(f)

        with open(directory / "index_info.json") as f:
            info = json.load(f)
        self.embedding_dim = info.get("embedding_dim", self.embedding_dim)
        self.index_type = info.get("index_type", self.index_type)

        logger.info("FAISS index loaded ← %s  (%d vectors)", directory, self.index.ntotal)

    @property
    def size(self) -> int:
        return self.index.ntotal if self.index else 0
