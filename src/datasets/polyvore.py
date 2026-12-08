"""Polyvore dataset module — wraps Marqo/polyvore from Hugging Face."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)


def load_polyvore_metadata(metadata_path: Path | str | None = None) -> dict[str, Any]:
    """Load Polyvore metadata JSON."""
    if metadata_path is None:
        metadata_path = Path.home() / "fashion-ai-project" / "datasets" / "Polyvore" / "polyvore_marqo_metadata.json"
    metadata_path = Path(metadata_path)
    with open(metadata_path) as f:
        data = json.load(f)
    return data


class PolyvoreDataset:
    """Polyvore item dataset.

    Each item has: item_id, category (string), text (description), image_path.
    Items are loaded from the pre-saved metadata JSON.
    Corrupt images are skipped.
    """

    def __init__(self, metadata_path: Path | str | None = None, category: str | None = None):
        data = load_polyvore_metadata(metadata_path)
        items = data["items"]
        if category:
            items = [i for i in items if i["category"] == category]
        # Filter out items with missing/corrupt images
        self.items = []
        skipped = 0
        for item in items:
            p = Path(item["image_path"])
            if p.exists() and p.stat().st_size > 1000:
                self.items.append(item)
            else:
                skipped += 1
        if skipped:
            logger.warning("PolyvoreDataset: skipped %d items with missing/bad images", skipped)
        logger.info("PolyvoreDataset: %d items (category=%s)", len(self.items), category)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        try:
            img = Image.open(item["image_path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        return {
            "image": img,
            "item_id": item["item_id"],
            "category": item["category"],
            "text": item["text"],
        }
