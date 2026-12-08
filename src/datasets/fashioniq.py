"""
FashionIQ Dataset Loader

Reads the FashionIQ dataset with the following structure:
  fashionIQ_dataset/
    images/{image_id}.png          — 74,381 PNG images
    captions/cap.{cat}.{split}.json — caption triplets
    image_splits/split.{cat}.{split}.json — image split assignments

Each caption triplet: {target, candidate, captions}
  - target: reference image ID
  - candidate: target image ID (the one being described)
  - captions: list of relative captions describing how candidate differs from target

Usage:
  ds = FashionIQDataset(split="train")
  item = ds[0]  # {image, image_id, captions, categories, splits, ...}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ── Metadata loader ─────────────────────────────────────────────────────
def load_fashioniq_metadata(metadata_path: Path | str | None = None) -> dict:
    """Load the preprocessed FashionIQ metadata JSON."""
    if metadata_path is None:
        from src.config import get_config
        metadata_path = get_config().paths.fashioniq_metadata
    else:
        metadata_path = Path(metadata_path)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"FashionIQ metadata not found: {metadata_path}\n"
            "Run scripts/generate_fashioniq_metadata.py first."
        )

    with open(metadata_path) as f:
        return json.load(f)


def generate_fashioniq_metadata(
    data_root: Path | str,
    output_path: Path | str,
) -> dict:
    """Build metadata from raw FashionIQ files.

    Produces one record per image with categories, splits, and captions.
    Also saves the triplet structure for retrieval evaluation.
    """
    data_root = Path(data_root)
    images_dir = data_root / "images"
    captions_dir = data_root / "captions"
    splits_dir = data_root / "image_splits"

    # 1. Load splits: image_id → {categories, splits}
    image_info: dict[str, dict[str, Any]] = {}
    for fpath in splits_dir.glob("*.json"):
        parts = fpath.stem.split(".")
        cat, split = parts[1], parts[2]
        with open(fpath) as f:
            ids = json.load(f)
        for iid in ids:
            info = image_info.setdefault(iid, {"categories": set(), "splits": set()})
            info["categories"].add(cat)
            info["splits"].add(split)

    # 2. Load captions: candidate_id → list of captions + triplet info
    caption_map: dict[str, dict[str, Any]] = {}
    triplet_map: dict[str, list[dict]] = {}

    for fpath in captions_dir.glob("*.json"):
        parts = fpath.stem.split(".")
        cat, split = parts[1], parts[2]
        with open(fpath) as f:
            triplets = json.load(f)
        for entry in triplets:
            cand = entry.get("candidate", "")
            target = entry.get("target", "")
            caps = entry.get("captions", [])

            # Per-image captions
            if cand:
                info = caption_map.setdefault(cand, {"captions": set(), "categories": set(), "splits": set()})
                info["captions"].update(caps)
                info["categories"].add(cat)
                info["splits"].add(split)

            # Triplet index (for retrieval evaluation)
            if cand:
                triplet_map.setdefault(cand, []).append({
                    "target": target,
                    "captions": caps,
                    "category": cat,
                    "split": split,
                })

    # 3. Build records
    records: list[dict[str, Any]] = []
    total_png = sum(1 for _ in images_dir.glob("*.png"))

    for img_path in sorted(images_dir.glob("*.png")):
        image_id = img_path.stem
        info = image_info.get(image_id, {"categories": [], "splits": []})
        cap_info = caption_map.get(image_id, {"captions": [], "categories": set(), "splits": set()})

        record = {
            "image_id": image_id,
            "image_path": str(img_path.relative_to(images_dir.parent.parent.parent)),  # relative to project root
            "categories": sorted(info.get("categories", [])),
            "splits": sorted(info.get("splits", [])),
            "captions": list(cap_info.get("captions", [])),
            "num_captions": len(cap_info.get("captions", [])),
            "triplets": triplet_map.get(image_id, []),
        }
        records.append(record)

    # Statistics
    cat_counts = {}
    split_counts = {}
    for r in records:
        for c in r["categories"]:
            cat_counts[c] = cat_counts.get(c, 0) + 1
        for s in r["splits"]:
            split_counts[s] = split_counts.get(s, 0) + 1

    captioned = sum(1 for r in records if r["num_captions"] > 0)

    metadata = {
        "dataset": "FashionIQ",
        "total_images": len(records),
        "images_with_captions": captioned,
        "total_png_on_disk": total_png,
        "categories": cat_counts,
        "splits": split_counts,
        "records": records,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "FashionIQ metadata saved → %s (%d records, %d captioned)",
        output_path, len(records), captioned,
    )
    return metadata


# ── Dataset ─────────────────────────────────────────────────────────────
class FashionIQDataset(Dataset):
    """PyTorch Dataset over FashionIQ images.

    Each sample returns:
        image         — PIL Image (RGB) or tensor (if transform given)
        image_id      — ASIN string identifier
        captions      — list of relative captions
        categories    — list of garment categories
        splits        — list of dataset splits
    """

    def __init__(
        self,
        data_root: Path | str | None = None,
        metadata_path: Path | str | None = None,
        transform: Callable | None = None,
        split: str | None = None,
        category: str | None = None,
        max_samples: int | None = None,
        require_captions: bool = False,
    ):
        from src.config import get_config
        cfg = get_config()

        self.data_root = Path(data_root) if data_root else Path(cfg.paths.fashioniq_root)
        metadata_path = Path(metadata_path) if metadata_path else cfg.paths.fashioniq_metadata

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"FashionIQ metadata not found: {metadata_path}\n"
                "Run scripts/generate_fashioniq_metadata.py first."
            )

        self.transform = transform
        self.records = self._load_records(
            metadata_path, split=split, category=category,
            max_samples=max_samples, require_captions=require_captions,
        )
        logger.info("FashionIQDataset: %d records (split=%s cat=%s)", len(self.records), split, category)

    def _load_records(self, metadata_path: Path, split: str | None,
                      category: str | None, max_samples: int | None,
                      require_captions: bool) -> list[dict]:
        with open(metadata_path) as f:
            meta = json.load(f)

        records = meta.get("records", [])
        if split:
            records = [r for r in records if split in r.get("splits", [])]
        if category:
            records = [r for r in records if category in r.get("categories", [])]
        if require_captions:
            records = [r for r in records if r.get("num_captions", 0) > 0]
        if max_samples is not None:
            records = records[:max_samples]
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img_rel = rec["image_path"]
        img_path = self.data_root / ".." / img_rel  # navigate relative path

        # Resolve image path
        if not img_path.exists():
            # Try direct: images_dir / image_id.png
            img_path = self.data_root / "images" / f"{rec['image_id']}.png"
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "image_id": rec["image_id"],
            "captions": rec.get("captions", []),
            "categories": rec.get("categories", []),
            "splits": rec.get("splits", []),
            "num_captions": rec.get("num_captions", 0),
        }
