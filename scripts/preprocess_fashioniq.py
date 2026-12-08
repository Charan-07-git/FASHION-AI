"""
FashionIQ Dataset Preprocessor

Downloads, extracts, and prepares the FashionIQ dataset for fashion retrieval.

Usage:
    python scripts/preprocess_fashioniq.py --data-root datasets/FashionIQ
    python scripts/preprocess_fashioniq.py --data-root datasets/FashionIQ --image-size 224
    python scripts/preprocess_fashioniq.py --verify-only
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# FashionIQ categories
FASHIONIQ_CATEGORIES = {
    "dress": {"id": 0, "train_captions": "final_train_captions_dress.json", "val_captions": "final_val_captions_dress.json"},
    "shirt": {"id": 1, "train_captions": "final_train_captions_shirt.json", "val_captions": "final_val_captions_shirt.json"},
    "toptee": {"id": 2, "train_captions": "final_train_captions_toptee.json", "val_captions": "final_val_captions_toptee.json"},
    "shorts": {"id": 3, "train_captions": "final_train_captions_shorts.json", "val_captions": "final_val_captions_shorts.json"},
}


def verify_dataset(data_root: Path) -> bool:
    """Verify that the FashionIQ dataset exists and is valid."""
    print("=" * 60)
    print("  FashionIQ Dataset Verification")
    print("=" * 60)

    issues = []

    # Check directory structure
    images_dir = data_root / "images"
    captions_dir = data_root / "captions"

    if not images_dir.exists():
        issues.append(f"Missing images directory: {images_dir}")
        print(f"  [X] Images directory not found: {images_dir}")
    else:
        img_count = len(list(images_dir.glob("*.jpg")))
        if img_count == 0:
            img_count = len(list(images_dir.glob("*.png")))
        print(f"  [OK] Images directory: {images_dir} ({img_count} images)")
        if img_count == 0:
            issues.append("No images found in images/")

    if not captions_dir.exists():
        issues.append(f"Missing captions directory: {captions_dir}")
        print(f"  [X] Captions directory not found: {captions_dir}")
    else:
        caption_files = list(captions_dir.glob("*.json"))
        print(f"  [OK] Captions directory: {captions_dir} ({len(caption_files)} files)")
        for f in caption_files:
            print(f"       - {f.name}")

    # Check for preprocessed data
    preprocessed_dir = data_root / "preprocessed"
    if preprocessed_dir.exists():
        meta_path = preprocessed_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            print(f"  [OK] Preprocessed data found: {meta['total_pairs']} pairs")
        else:
            print(f"  [--] Preprocessed directory exists but no metadata.json")
    else:
        print(f"  [--] No preprocessed data yet (run preprocessing first)")

    if issues:
        print(f"\n  Issues found: {len(issues)}")
        for issue in issues:
            print(f"    - {issue}")
        return False

    print(f"\n  Dataset verification: PASSED")
    return True


def load_captions(captions_dir: Path, split: str = "train") -> dict:
    """Load and parse FashionIQ captions for all categories."""
    all_captions = {}

    for cat_name, cat_info in FASHIONIQ_CATEGORIES.items():
        caption_file = captions_dir / cat_info[f"{split}_captions"]
        if not caption_file.exists():
            print(f"  Warning: {caption_file} not found, skipping {cat_name}")
            continue

        with open(caption_file) as f:
            captions = json.load(f)

        # FashionIQ format: list of dicts with keys:
        # "candidate": image_id, "captions": [list of relative captions], "ref": reference image_id
        for entry in captions:
            candidate_id = entry.get("candidate", "")
            ref_id = entry.get("ref", "")
            caption_list = entry.get("captions", [])

            if candidate_id not in all_captions:
                all_captions[candidate_id] = {
                    "category": cat_name,
                    "captions": [],
                }
            all_captions[candidate_id]["captions"].extend(caption_list)

    return all_captions


def find_image_file(images_dir: Path, item_id: str) -> Path:
    """Find image file for an item ID (try different extensions)."""
    for ext in [".jpg", ".jpeg", ".png", ".JPEG"]:
        img_path = images_dir / f"{item_id}{ext}"
        if img_path.exists():
            return img_path
    return None


def resize_image(image_path: Path, output_path: Path, size: int = 224):
    """Resize image to target size while maintaining aspect ratio."""
    try:
        img = Image.open(image_path).convert("RGB")

        # Resize with padding
        ratio = size / max(img.size)
        new_size = tuple(int(x * ratio) for x in img.size)
        img = img.resize(new_size, Image.Resampling.LANCZOS)

        # Create square image with padding
        new_img = Image.new("RGB", (size, size), (128, 128, 128))
        paste_x = (size - new_size[0]) // 2
        paste_y = (size - new_size[1]) // 2
        new_img.paste(img, (paste_x, paste_y))

        new_img.save(output_path, "JPEG", quality=95)
        return True
    except Exception as e:
        print(f"  Error resizing {image_path}: {e}")
        return False


def process_dataset(data_root: Path, image_size: int = 224, max_samples: int = None):
    """Process the FashionIQ dataset."""
    print("=" * 60)
    print("  FashionIQ Dataset Processing")
    print("=" * 60)

    images_dir = data_root / "images"
    captions_dir = data_root / "captions"
    output_dir = data_root / "preprocessed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each split
    all_pairs = []
    for split in ["train", "val"]:
        print(f"\nProcessing {split} split...")
        captions = load_captions(captions_dir, split)

        if not captions:
            continue

        split_pairs = []
        for i, (item_id, info) in enumerate(tqdm(captions.items(), desc=f"  {split}")):
            if max_samples and i >= max_samples:
                break

            img_path = find_image_file(images_dir, item_id)
            if img_path is None:
                continue

            pair = {
                "item_id": item_id,
                "image_path": str(img_path.relative_to(images_dir)),
                "category": info["category"],
                "captions": info["captions"],
                "split": split,
            }
            split_pairs.append(pair)

        print(f"  Found {len(split_pairs)} pairs with valid images")
        all_pairs.extend(split_pairs)

    # Count statistics
    print(f"\nTotal pairs: {len(all_pairs)}")

    category_counts = defaultdict(int)
    split_counts = defaultdict(int)
    for pair in all_pairs:
        category_counts[pair["category"]] += 1
        split_counts[pair["split"]] += 1

    print("\nCategory distribution:")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat:>15}: {count:>6}")

    print("\nSplit distribution:")
    for split, count in sorted(split_counts.items()):
        print(f"  {split:>8}: {count:>6}")

    # Save metadata
    metadata = {
        "dataset": "FashionIQ",
        "total_pairs": len(all_pairs),
        "categories": dict(category_counts),
        "splits": dict(split_counts),
        "pairs": all_pairs,
    }

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved metadata to {metadata_path}")

    # Create caption index for quick lookup
    caption_index = {}
    for pair in all_pairs:
        caption_index[pair["item_id"]] = {
            "captions": pair["captions"],
            "category": pair["category"],
        }

    caption_index_path = output_dir / "caption_index.json"
    with open(caption_index_path, "w") as f:
        json.dump(caption_index, f, indent=2)
    print(f"Saved caption index to {caption_index_path}")

    # Create train/val split files
    train_pairs = [p for p in all_pairs if p["split"] == "train"]
    val_pairs = [p for p in all_pairs if p["split"] == "val"]

    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        split_path = output_dir / f"{split_name}_pairs.json"
        with open(split_path, "w") as f:
            json.dump(split_pairs, f, indent=2)
        print(f"Saved {split_name} split to {split_path}")

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess FashionIQ dataset for fashion retrieval"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="datasets/FashionIQ",
        help="Root directory of the FashionIQ dataset"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Target image size (default: 224)"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (for testing)"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify dataset availability, don't process"
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)

    if not data_root.exists():
        print(f"ERROR: Dataset directory not found: {data_root}")
        print(f"\nPlease download the FashionIQ dataset first.")
        print(f"See datasets/DOWNLOAD_GUIDE.md for instructions.")
        sys.exit(1)

    if args.verify_only:
        success = verify_dataset(data_root)
        sys.exit(0 if success else 1)

    # Verify and process
    if not verify_dataset(data_root):
        print("\nDataset verification failed. Please fix the issues above.")
        sys.exit(1)

    process_dataset(data_root, args.image_size, args.max_samples)

    print("\n" + "=" * 60)
    print("  FashionIQ preprocessing complete!")
    print("=" * 60)
    print(f"  Output: {data_root / 'preprocessed'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
