"""
Project configuration loader.

Reads configs/config.yaml and exposes typed config objects.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def _load_yaml() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


_RAW = _load_yaml()


# ── Paths ──────────────────────────────────────────────────────────────────
@dataclass
class Paths:
    project_root: Path = PROJECT_ROOT
    data_root: Path = PROJECT_ROOT / _RAW.get("paths", {}).get("data_root", "datasets")
    output_root: Path = PROJECT_ROOT / _RAW.get("paths", {}).get("output_root", "outputs")
    embedding_root: Path = PROJECT_ROOT / _RAW.get("paths", {}).get("embedding_root", "embeddings")
    index_root: Path = PROJECT_ROOT / _RAW.get("paths", {}).get("index_root", "embeddings/faiss")
    checkpoint_root: Path = PROJECT_ROOT / _RAW.get("paths", {}).get("checkpoint_root", "checkpoints")
    log_root: Path = PROJECT_ROOT / _RAW.get("paths", {}).get("log_root", "logs")

    # Convenience properties
    @property
    def deepfashion2_train_images(self) -> Path:
        return PROJECT_ROOT / _RAW.get("datasets", {}).get("deepfashion2", {}).get(
            "train_images", "datasets/DeepFashion2/train/image"
        )

    @property
    def deepfashion2_train_annos(self) -> Path:
        return PROJECT_ROOT / _RAW.get("datasets", {}).get("deepfashion2", {}).get(
            "train_annotations", "datasets/DeepFashion2/train/annos"
        )

    @property
    def deepfashion2_matching_pairs(self) -> Path:
        return PROJECT_ROOT / _RAW.get("datasets", {}).get("deepfashion2", {}).get(
            "matching_pairs", "datasets/DeepFashion2/matching_pairs.json"
        )

    @property
    def deepfashion2_metadata(self) -> Path:
        return PROJECT_ROOT / _RAW.get("datasets", {}).get("deepfashion2", {}).get(
            "metadata_output", "data/deepfashion2_metadata.json"
        )

    # ── FashionIQ ──
    @property
    def fashioniq_root(self) -> Path:
        return PROJECT_ROOT / _RAW.get("datasets", {}).get("fashioniq", {}).get(
            "root", "datasets/FashionIQ"
        )

    @property
    def fashioniq_images(self) -> Path:
        return self.fashioniq_root / "fashionIQ_dataset" / "images"

    @property
    def fashioniq_metadata(self) -> Path:
        return PROJECT_ROOT / _RAW.get("datasets", {}).get("fashioniq", {}).get(
            "metadata_output", "data/fashioniq_metadata.json"
        )

    @property
    def fashioniq_embeddings(self) -> Path:
        return PROJECT_ROOT / "embeddings" / "fashioniq"

    # ── Polyvore ──
    @property
    def polyvore_metadata(self) -> Path:
        return PROJECT_ROOT / "datasets" / "Polyvore" / "polyvore_marqo_metadata.json"

    @property
    def polyvore_embeddings(self) -> Path:
        return PROJECT_ROOT / "embeddings" / "polyvore"

    def ensure_dirs(self):
        for p in [
            self.output_root, self.embedding_root, self.index_root,
            self.checkpoint_root, self.log_root,
            self.project_root / "data",
        ]:
            p.mkdir(parents=True, exist_ok=True)


# ── Model ──────────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    clip_model: str = _RAW.get("model", {}).get("clip_model", "ViT-B-32")
    clip_pretrained: str = _RAW.get("model", {}).get("clip_pretrained", "laion2b_s34b_b79k")
    image_size: int = _RAW.get("model", {}).get("image_size", 224)
    embedding_dim: int = _RAW.get("model", {}).get("embedding_dim", 512)
    max_text_length: int = _RAW.get("model", {}).get("max_text_length", 77)
    use_fp16: bool = _RAW.get("model", {}).get("use_fp16", True)


# ── Embedding ──────────────────────────────────────────────────────────────
@dataclass
class EmbeddingConfig:
    batch_size: int = _RAW.get("embedding", {}).get("batch_size", 64)
    num_workers: int = _RAW.get("embedding", {}).get("num_workers", 4)
    checkpoint_every: int = _RAW.get("embedding", {}).get("checkpoint_every", 5000)
    resume_from_checkpoint: str | None = _RAW.get("embedding", {}).get("resume_from_checkpoint")
    max_samples: int | None = _RAW.get("embedding", {}).get("max_samples")


# ── FAISS ──────────────────────────────────────────────────────────────────
@dataclass
class FAISSConfig:
    index_type: str = _RAW.get("faiss", {}).get("index_type", "IVF100,Flat")
    nprobe: int = _RAW.get("faiss", {}).get("nprobe", 10)
    use_gpu: bool = _RAW.get("faiss", {}).get("use_gpu", False)


# ── Search ─────────────────────────────────────────────────────────────────
@dataclass
class SearchConfig:
    top_k: int = _RAW.get("search", {}).get("top_k", 20)
    score_threshold: float = _RAW.get("search", {}).get("score_threshold", 0.0)


# ── Aggregated config ──────────────────────────────────────────────────────
@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    model: ModelConfig = field(default_factory=ModelConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    faiss: FAISSConfig = field(default_factory=FAISSConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    categories: dict = field(default_factory=lambda: _RAW.get("deepfashion2_categories", {}))
    category_groups: dict = field(default_factory=lambda: _RAW.get("category_groups", {}))


def get_config() -> Config:
    """Return a singleton Config instance."""
    return Config()
