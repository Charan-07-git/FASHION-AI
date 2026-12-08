"""
DeepFashion2 Dataset Preprocessor

Parses the real DeepFashion2 structure:
  datasets/DeepFashion2/
    train/
      image/   ← JPEG images (000001.jpg …)
      annos/   ← per-image JSON annotations (000001.json …)
    matching_pairs.json

Outputs:
  data/deepfashion2_metadata.json   ← one record per image

Usage:
    python scripts/preprocess_deepfashion2.py
    python scripts/preprocess_deepfashion2.py --max-samples 1000
    python scripts/preprocess_deepfashion2.py --verify-only
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# ── Category mapping ──────────────────────────────────────────────────────
DEEPFASHION2_CATEGORIES = {
    1: "short sleeve top",
    2: "long sleeve top",
    3: "short sleeve outwear",
    4: "long sleeve outwear",
    5: "vest",
    6: "sling",
    7: "shorts",
    8: "trousers",
    9: "skirt",
    10: "short sleeve dress",
    11: "long sleeve dress",
    12: "vest dress",
    13: "sling dress",
}

CATEGORY_GROUPS = {
    "top": [1, 2, 5, 6],
    "outerwear": [3, 4],
    "bottom": [7, 8, 9],
    "dress": [10, 11, 12, 13],
}


# ── Helpers ────────────────────────────────────────────────────────────────
def get_category_group(category_id: int) -> str:
    for group, ids in CATEGORY_GROUPS.items():
        if category_id in ids:
            return group
    return "other"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        import yaml
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    return {}


# ── Verification ──────────────────────────────────────────────────────────
def verify_dataset(data_root: Path) -> bool:
    print("=" * 60)
    print("  DeepFashion2 Dataset Verification")
    print("=" * 60)

    issues: list[str] = []

    # Correct paths: train/image/ and train/annos/
    img_dir = data_root / "train" / "image"
    ann_dir = data_root / "train" / "annos"

    if not img_dir.exists():
        issues.append(f"Missing directory: {img_dir}")
        print(f"  [X] Images directory not found: {img_dir}")
    else:
        img_count = sum(1 for _ in img_dir.glob("*.jpg"))
        print(f"  [OK] Images: {img_dir}  ({img_count} files)")
        if img_count == 0:
            issues.append("No .jpg files in train/image/")

    if not ann_dir.exists():
        issues.append(f"Missing directory: {ann_dir}")
        print(f"  [X] Annotations directory not found: {ann_dir}")
    else:
        ann_count = sum(1 for _ in ann_dir.glob("*.json"))
        print(f"  [OK] Annotations: {ann_dir}  ({ann_count} files)")
        if ann_count == 0:
            issues.append("No .json files in train/annos/")

    # Matching pairs
    mp = data_root / "matching_pairs.json"
    if mp.exists():
        size_mb = mp.stat().st_size / (1024 * 1024)
        print(f"  [OK] matching_pairs.json  ({size_mb:.1f} MB)")
    else:
        print(f"  [--] matching_pairs.json not found (optional)")

    # Check preprocessed metadata
    meta_path = PROJECT_ROOT / "data" / "deepfashion2_metadata.json"
    if meta_path.exists():
        size_mb = meta_path.stat().st_size / (1024 * 1024)
        print(f"  [OK] deepfashion2_metadata.json  ({size_mb:.1f} MB)")
    else:
        print(f"  [--] deepfashion2_metadata.json not yet generated")

    if issues:
        print(f"\n  Issues found: {len(issues)}")
        for issue in issues:
            print(f"    - {issue}")
        return False

    print("\n  Dataset verification: PASSED")
    return True


# ── Annotation loading ────────────────────────────────────────────────────
def parse_single_annotation(anno_path: Path, image_filename: str) -> dict | None:
    """Parse one per-image JSON annotation file."""
    try:
        with open(anno_path) as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    items = []
    for item_key in ("item1", "item2"):
        item_data = raw.get(item_key)
        if not item_data:
            continue
        cat_id = item_data.get("category_id", 0)
        items.append({
            "category_id": cat_id,
            "category_name": DEEPFASHION2_CATEGORIES.get(cat_id, "unknown"),
            "category_group": get_category_group(cat_id),
            "bounding_box": item_data.get("bounding_box", []),
            "landmarks": item_data.get("landmarks", []),
            "segmentation_points": len(item_data.get("segmentation", [])),
            "scale": item_data.get("scale", 0),
            "viewpoint": item_data.get("viewpoint", 0),
            "zoom_in": item_data.get("zoom_in", 0),
            "style": item_data.get("style", 0),
            "occlusion": item_data.get("occlusion", 0),
        })

    if not items:
        return None

    # Determine primary item (first one)
    primary = items[0]
    pair_id = raw.get("pair_id", 0)
    source = raw.get("source", "")

    return {
        "image_path": f"train/image/{image_filename}",
        "annotation_path": f"train/annos/{anno_path.name}",
        "pair_id": pair_id,
        "source": source,
        "category": primary["category_name"],
        "category_id": primary["category_id"],
        "category_group": primary["category_group"],
        "bounding_box": primary["bounding_box"],
        "landmarks": primary["landmarks"],
        "segmentation_points": primary["segmentation_points"],
        "scale": primary["scale"],
        "viewpoint": primary["viewpoint"],
        "zoom_in": primary["zoom_in"],
        "style": primary["style"],
        "occlusion": primary["occlusion"],
        "num_items": len(items),
    }


def generate_metadata(
    data_root: Path,
    output_path: Path,
    max_samples: int | None = None,
) -> dict:
    """Iterate through train/annos/ and build metadata JSON."""
    ann_dir = data_root / "train" / "annos"
    img_dir = data_root / "train" / "image"

    if not ann_dir.exists():
        print(f"ERROR: Annotation directory not found: {ann_dir}")
        sys.exit(1)
    if not img_dir.exists():
        print(f"ERROR: Image directory not found: {img_dir}")
        sys.exit(1)

    ann_files = sorted(ann_dir.glob("*.json"))
    total = len(ann_files)
    if max_samples:
        ann_files = ann_files[:max_samples]

    print(f"\nProcessing {len(ann_files)} / {total} annotations …")
    t0 = time.time()

    records: list[dict] = []
    skipped = 0

    for i, ann_file in enumerate(ann_files):
        img_name = ann_file.stem + ".jpg"
        img_path = img_dir / img_name
        if not img_path.exists():
            skipped += 1
            continue

        record = parse_single_annotation(ann_file, img_name)
        if record is None:
            skipped += 1
            continue

        records.append(record)

        if (i + 1) % 10000 == 0:
            elapsed = time.time() - t0
            print(f"  [{i + 1}/{len(ann_files)}]  {elapsed:.1f}s  "
                  f"records={len(records)}  skipped={skipped}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s — {len(records)} records, {skipped} skipped")

    # Category distribution
    cat_counts = defaultdict(int)
    group_counts = defaultdict(int)
    for r in records:
        cat_counts[r["category"]] += 1
        group_counts[r["category_group"]] += 1

    print("\nCategory distribution:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat:>25s}: {count:>7d}")

    print("\nGroup distribution:")
    for grp, count in sorted(group_counts.items(), key=lambda x: -x[1]):
        print(f"  {grp:>15s}: {count:>7d}")

    metadata = {
        "dataset": "DeepFashion2",
        "split": "train",
        "total_images": len(records),
        "skipped": skipped,
        "categories": dict(cat_counts),
        "groups": dict(group_counts),
        "category_mapping": {str(k): v for k, v in DEEPFASHION2_CATEGORIES.items()},
        "records": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=2)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved metadata → {output_path}  ({size_mb:.1f} MB)")
    return metadata


# ── Matching-pairs helper ─────────────────────────────────────────────────
def fix_matching_pairs(data_root: Path) -> list[dict]:
    """Load matching_pairs.json and replace invalid absolute paths with local ones."""
    mp_path = data_root / "matching_pairs.json"
    if not mp_path.exists():
        return []

    with open(mp_path) as f:
        pairs = json.load(f)

    fixed: list[dict] = []
    for pair in pairs:
        new_pair = {"pair_id": pair.get("pair_id", 0), "source": pair.get("source", "")}
        for slot in ("item1", "item2"):
            item = pair.get(slot, {})
            # Original path looks like /home/sahir/files/train/image/XXXXXX.jpg
            orig = item.get("path", "")
            filename = Path(orig).name if orig else ""
            new_pair[slot] = {
                "image_path": f"train/image/{filename}" if filename else "",
                "category_id": item.get("category_id", 0),
                "bounding_box": item.get("bounding_box", []),
            }
        fixed.append(new_pair)

    print(f"Loaded {len(fixed)} matching pairs from {mp_path.name}")
    return fixed


# ── CLI ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Preprocess DeepFashion2 dataset (real structure)"
    )
    parser.add_argument("--data-root", type=str, default=None,
                        help="Override DeepFashion2 root (default: from config.yaml)")
    parser.add_argument("--output", type=str, default=None,
                        help="Override metadata output path")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit number of annotations to process (for testing)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only verify, do not process")
    args = parser.parse_args()

    cfg = load_config()
    ds_cfg = cfg.get("datasets", {}).get("deepfashion2", {})

    data_root = Path(args.data_root) if args.data_root else Path(ds_cfg.get("root", "datasets/DeepFashion2"))
    output_path = Path(args.output) if args.output else Path(ds_cfg.get("metadata_output", "data/deepfashion2_metadata.json"))

    if not data_root.exists():
        print(f"ERROR: Dataset directory not found: {data_root}")
        print("Download DeepFashion2 first — see datasets/DOWNLOAD_GUIDE.md")
        sys.exit(1)

    if args.verify_only:
        ok = verify_dataset(data_root)
        sys.exit(0 if ok else 1)

    if not verify_dataset(data_root):
        print("\nFix the issues above before running preprocessing.")
        sys.exit(1)

    generate_metadata(data_root, output_path, args.max_samples)

    # Also fix matching pairs
    pairs = fix_matching_pairs(data_root)
    if pairs:
        pairs_path = output_path.parent / "deepfashion2_matching_pairs_fixed.json"
        with open(pairs_path, "w") as f:
            json.dump(pairs, f, indent=2)
        print(f"Saved fixed matching pairs → {pairs_path}")

    print("\n" + "=" * 60)
    print("  DeepFashion2 preprocessing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
