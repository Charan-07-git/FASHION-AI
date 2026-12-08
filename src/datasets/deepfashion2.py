"""
DeepFashion2 Dataset Loader

Reads the metadata JSON produced by scripts/preprocess_deepfashion2.py
and provides a PyTorch Dataset for embedding generation.

Expected directory layout (already verified):
  datasets/DeepFashion2/
    train/
      image/    ← 191,961 JPEGs
      annos/    ← 191,961 per-image JSONs
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def load_deepfashion2_metadata(metadata_path: Path | str | None = None) -> dict:
    """Load the preprocessed metadata JSON.

    If *metadata_path* is not given, the default location
    ``data/deepfashion2_metadata.json`` is tried.
    """
    if metadata_path is None:
        from src.config import get_config
        metadata_path = get_config().paths.deepfashion2_metadata
    else:
        metadata_path = Path(metadata_path)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}\n"
            "Run: python scripts/preprocess_deepfashion2.py"
        )

    with open(metadata_path) as f:
        return json.load(f)


class DeepFashion2Dataset(Dataset):
    """PyTorch Dataset over DeepFashion2 training images.

    Each sample returns:
        image   — PIL Image (RGB)
        item_id — filename stem, e.g. "000001"
        category, category_id, bounding_box, …  — annotation fields
    """

    def __init__(
        self,
        data_root: Path | str | None = None,
        metadata_path: Path | str | None = None,
        transform: Callable | None = None,
        max_samples: int | None = None,
    ):
        """
        Parameters
        ----------
        data_root : Path
            Root of the DeepFashion2 dataset (contains train/).
        metadata_path : Path
            Path to deepfashion2_metadata.json.
        transform : callable
            Image transform applied before returning.
        max_samples : int | None
            If set, limit the dataset size (useful for quick tests).
        """
        from src.config import get_config
        cfg = get_config()

        if data_root is None:
            data_root = cfg.paths.data_root / "DeepFashion2"
        self.data_root = Path(data_root)

        if metadata_path is None:
            metadata_path = cfg.paths.deepfashion2_metadata
        self.metadata_path = Path(metadata_path)

        self.transform = transform
        self.records = self._load_records(max_samples)
        logger.info("DeepFashion2Dataset: %d records", len(self.records))

    def _load_records(self, max_samples: int | None) -> list[dict]:
        with open(self.metadata_path) as f:
            meta = json.load(f)
        records = meta.get("records", [])
        if max_samples is not None:
            records = records[:max_samples]
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img_path = self.data_root / rec["image_path"]

        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "item_id": Path(rec["image_path"]).stem,
            "category": rec.get("category", ""),
            "category_id": rec.get("category_id", 0),
            "category_group": rec.get("category_group", ""),
            "bounding_box": rec.get("bounding_box", []),
            "pair_id": rec.get("pair_id", 0),
            "source": rec.get("source", ""),
            "image_path": rec["image_path"],
        }
