"""
Polyvore Outfit Dataset Preprocessor

Downloads, extracts, and prepares the Polyvore Outfit dataset for fashion retrieval.

Usage:
    python scripts/preprocess_polyvore.py --data-root datasets/Polyvore
    python scripts/preprocess_polyvore.py --data-root datasets/Polyvore --image-size 224
    python scripts/preprocess_polyvore.py --verify-only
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


# Polyvore categories
POLYVORE_CATEGORIES = {
    1: "tops",
    2: "bottoms",
    3: "shoes",
    4: "bags",
    5: "accessories",
    6: "outerwear",
    7: "dresses",
    8: "jumpsuits",
    9: "jewelry",
}


def verify_dataset(data_root: Path) -> bool:
    """Verify that the Polyvore dataset exists and is valid."""
    print("=" * 60)
    print("  Polyvore Outfit Dataset Verification")
    print("=" * 60)

    issues = []

    # Check directory structure
    images_dir = data_root / "images"
    metadata_dir = data_root / "metadata"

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

    if not metadata_dir.exists():
        issues.append(f"Missing metadata directory: {metadata_dir}")
        print(f"  [X] Metadata directory not found: {metadata_dir}")
    else:
        meta_files = list(metadata_dir.glob("*.json"))
        print(f"  [OK] Metadata directory: {metadata_dir} ({len(meta_files)} files)")
        for f in meta_files:
            print(f"       - {f.name}")

    # Check for preprocessed data
    preprocessed_dir = data_root / "preprocessed"
    if preprocessed_dir.exists():
        meta_path = preprocessed_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            print(f"  [OK] Preprocessed data found: {meta['total_outfits']} outfits")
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


def load_metadata(metadata_dir: Path) -> tuple:
    """Load and parse Polyvore metadata."""
    # Try different possible file names
    outfits_file = None
    items_file = None

    for name in ["outfits.json", "final_outfit_data.json", "outfit_data.json"]:
        path = metadata_dir / name
        if path.exists():
            outfits_file = path
            break

    for name in ["items.json", "final_item_data.json", "item_data.json"]:
        path = metadata_dir / name
        if path.exists():
            items_file = path
            break

    outfits = []
    items = []

    if outfits_file:
        print(f"  Loading outfits from {outfits_file}...")
        with open(outfits_file) as f:
            outfits = json.load(f)
        if isinstance(outfits, dict):
            outfits = list(outfits.values())
    else:
        print(f"  Warning: No outfits metadata file found")

    if items_file:
        print(f"  Loading items from {items_file}...")
        with open(items_file) as f:
            items = json.load(f)
        if isinstance(items, dict):
            items = list(items.values())
    else:
        print(f"  Warning: No items metadata file found")

    return outfits, items


def extract_outfit_info(outfit: dict) -> dict:
    """Extract information from an outfit entry."""
    outfit_id = outfit.get("outfit_id", outfit.get("id", ""))
    items = outfit.get("items", [])
    compatibility = outfit.get("compatibility", outfit.get("label", None))

    item_ids = []
    for item in items:
        if isinstance(item, dict):
            item_ids.append(item.get("item_id", item.get("id", "")))
        else:
            item_ids.append(str(item))

    return {
        "outfit_id": outfit_id,
        "item_ids": item_ids,
        "num_items": len(item_ids),
        "compatibility": compatibility,
    }


def extract_item_info(item: dict) -> dict:
    """Extract information from an item entry."""
    item_id = item.get("item_id", item.get("id", ""))
    image_path = item.get("image_path", item.get("url", ""))
    category_id = item.get("category_id", item.get("category", 0))
    description = item.get("description", item.get("text", ""))
    features = item.get("features", [])

    return {
        "item_id": item_id,
        "image_path": image_path,
        "category_id": category_id,
        "category_name": POLYVORE_CATEGORIES.get(category_id, "unknown"),
        "description": description,
        "features": features,
    }


def find_image_file(images_dir: Path, item_id: str) -> Path:
    """Find image file for an item ID."""
    for ext in [".jpg", ".jpeg", ".png", ".JPEG"]:
        img_path = images_dir / f"{item_id}{ext}"
        if img_path.exists():
            return img_path
    return None


def resize_image(image_path: Path, output_path: Path, size: int = 224):
    """Resize image to target size while maintaining aspect ratio."""
    try:
        img = Image.open(image_path).convert("RGB")

        ratio = size / max(img.size)
        new_size = tuple(int(x * ratio) for x in img.size)
        img = img.resize(new_size, Image.Resampling.LANCZOS)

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
    """Process the Polyvore dataset."""
    print("=" * 60)
    print("  Polyvore Outfit Dataset Processing")
    print("=" * 60)

    images_dir = data_root / "images"
    metadata_dir = data_root / "metadata"
    output_dir = data_root / "preprocessed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    print("\nLoading metadata...")
    outfits, items = load_metadata(metadata_dir)

    if not outfits and not items:
        print("  No metadata found. Please provide outfits.json and/or items.json")
        return None

    # Process outfits
    processed_outfits = []
    for i, outfit in enumerate(tqdm(outfits, desc="  Outfits")):
        if max_samples and i >= max_samples:
            break
        outfit_info = extract_outfit_info(outfit)
        processed_outfits.append(outfit_info)

    # Process items
    processed_items = []
    valid_images = 0
    for i, item in enumerate(tqdm(items, desc="  Items")):
        if max_samples and i >= max_samples:
            break
        item_info = extract_item_info(item)
        img_path = find_image_file(images_dir, item_info["item_id"])
        if img_path:
            item_info["image_path"] = str(img_path)
            valid_images += 1
        processed_items.append(item_info)

    # Statistics
    print(f"\nOutfits: {len(processed_outfits)}")
    print(f"Items: {len(processed_items)}")
    print(f"Items with images: {valid_images}")

    # Category distribution
    category_counts = defaultdict(int)
    for item in processed_items:
        category_counts[item["category_name"]] += 1

    print("\nCategory distribution:")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat:>15}: {count:>6}")

    # Outfit size distribution
    outfit_sizes = defaultdict(int)
    for outfit in processed_outfits:
        outfit_sizes[outfit["num_items"]] += 1

    print("\nOutfit size distribution:")
    for size, count in sorted(outfit_sizes.items()):
        print(f"  {size} items: {count:>6}")

    # Save metadata
    metadata = {
        "dataset": "Polyvore",
        "total_outfits": len(processed_outfits),
        "total_items": len(processed_items),
        "items_with_images": valid_images,
        "categories": dict(category_counts),
        "outfit_sizes": dict(outfit_sizes),
        "outfits": processed_outfits[:1000],  # Save first 1000 for quick reference
        "items": processed_items[:5000],  # Save first 5000 for quick reference
    }

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved metadata to {metadata_path}")

    # Create item index
    item_index = {}
    for item in processed_items:
        item_index[item["item_id"]] = {
            "category": item["category_name"],
            "description": item["description"],
            "has_image": find_image_file(images_dir, item["item_id"]) is not None,
        }

    item_index_path = output_dir / "item_index.json"
    with open(item_index_path, "w") as f:
        json.dump(item_index, f, indent=2)
    print(f"Saved item index to {item_index_path}")

    # Create outfit index
    outfit_index = {}
    for outfit in processed_outfits:
        outfit_index[outfit["outfit_id"]] = {
            "item_ids": outfit["item_ids"],
            "num_items": outfit["num_items"],
            "compatibility": outfit["compatibility"],
        }

    outfit_index_path = output_dir / "outfit_index.json"
    with open(outfit_index_path, "w") as f:
        json.dump(outfit_index, f, indent=2)
    print(f"Saved outfit index to {outfit_index_path}")

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Polyvore Outfit dataset for fashion retrieval"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="datasets/Polyvore",
        help="Root directory of the Polyvore dataset"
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
        print(f"\nPlease download the Polyvore dataset first.")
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
    print("  Polyvore preprocessing complete!")
    print("=" * 60)
    print(f"  Output: {data_root / 'preprocessed'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
