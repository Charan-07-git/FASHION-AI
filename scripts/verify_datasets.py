"""
Dataset Verification Script

Verifies all three datasets are properly set up and reports statistics.
Uses correct paths from configs/config.yaml.

Usage:
    python scripts/verify_datasets.py
    python scripts/verify_datasets.py --verbose
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        import yaml
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    return {}


def count_images(directory: Path, extensions: tuple = (".jpg", ".jpeg", ".png", ".JPEG")) -> int:
    if not directory.exists():
        return 0
    count = 0
    for ext in extensions:
        count += sum(1 for _ in directory.glob(f"*{ext}"))
    return count


def verify_deepfashion2(data_root: Path, verbose: bool = False) -> dict:
    result = {
        "name": "DeepFashion2",
        "status": "NOT FOUND",
        "images": 0,
        "annotations": 0,
        "preprocessed": False,
        "details": {},
    }

    img_dir = data_root / "train" / "image"
    ann_dir = data_root / "train" / "annos"
    meta_path = PROJECT_ROOT / "data" / "deepfashion2_metadata.json"

    if img_dir.exists():
        result["images"] = count_images(img_dir)
        result["status"] = "FOUND" if result["images"] > 0 else "EMPTY"

    if ann_dir.exists():
        result["annotations"] = sum(1 for _ in ann_dir.glob("*.json"))

    if meta_path.exists():
        result["preprocessed"] = True
        if verbose:
            with open(meta_path) as f:
                meta = json.load(f)
            result["details"] = {
                "total_images": meta.get("total_images", 0),
                "categories": meta.get("categories", {}),
                "groups": meta.get("groups", {}),
            }

    return result


def verify_fashioniq(data_root: Path, verbose: bool = False) -> dict:
    result = {
        "name": "FashionIQ",
        "status": "NOT FOUND",
        "images": 0,
        "captions": 0,
        "preprocessed": False,
        "details": {},
    }

    # Check for extracted content
    images_dir = data_root / "images"
    captions_dir = data_root / "captions"
    preprocessed_dir = data_root / "preprocessed"

    # Also check for the RAR archive
    rar_path = data_root / "fashionIQ_dataset.rar"

    if images_dir.exists():
        result["images"] = count_images(images_dir)
        result["status"] = "FOUND" if result["images"] > 0 else "EMPTY"
    elif rar_path.exists():
        result["status"] = "RAR DOWNLOADED (not extracted)"
    else:
        result["status"] = "NOT FOUND"

    if captions_dir.exists():
        result["captions"] = sum(1 for _ in captions_dir.glob("*.json"))

    if preprocessed_dir.exists() and (preprocessed_dir / "metadata.json").exists():
        result["preprocessed"] = True
        if verbose:
            with open(preprocessed_dir / "metadata.json") as f:
                meta = json.load(f)
            result["details"] = {
                "total_pairs": meta.get("total_pairs", 0),
                "categories": meta.get("categories", {}),
            }

    return result


def verify_polyvore(data_root: Path, verbose: bool = False) -> dict:
    result = {
        "name": "Polyvore",
        "status": "NOT FOUND",
        "images": 0,
        "metadata_files": 0,
        "preprocessed": False,
        "details": {},
    }

    images_dir = data_root / "images"
    metadata_dir = data_root / "metadata"
    preprocessed_dir = data_root / "preprocessed"
    tar_path = data_root / "polyvore.tar.gz"

    if images_dir.exists():
        result["images"] = count_images(images_dir)
        result["status"] = "FOUND" if result["images"] > 0 else "EMPTY"
    elif tar_path.exists():
        result["status"] = "ANNOTATIONS DOWNLOADED (images missing)"
    else:
        result["status"] = "NOT FOUND"

    if metadata_dir.exists():
        result["metadata_files"] = sum(1 for _ in metadata_dir.glob("*.json"))

    if preprocessed_dir.exists() and (preprocessed_dir / "metadata.json").exists():
        result["preprocessed"] = True
        if verbose:
            with open(preprocessed_dir / "metadata.json") as f:
                meta = json.load(f)
            result["details"] = {
                "total_outfits": meta.get("total_outfits", 0),
                "total_items": meta.get("total_items", 0),
                "categories": meta.get("categories", {}),
            }

    return result


def print_verification(results: list, verbose: bool = False):
    print("=" * 70)
    print("  Fashion AI Project — Dataset Verification")
    print("=" * 70)
    print()

    total_images = 0
    all_ready = True

    for result in results:
        status_icon = {
            "FOUND": "[OK]",
            "EMPTY": "[--]",
            "NOT FOUND": "[XX]",
        }.get(result["status"], "[??]")

        print(f"  {result['name']}")
        print(f"    Status:   {status_icon} {result['status']}")
        print(f"    Images:   {result['images']:>6}")
        print(f"    Annotations/Files: ", end="")

        if "annotations" in result:
            print(f"{result['annotations']:>6}")
        elif "captions" in result:
            print(f"{result['captions']:>6}")
        elif "metadata_files" in result:
            print(f"{result['metadata_files']:>6}")
        else:
            print("n/a")

        if "NOT FOUND" in result["status"]:
            all_ready = False
            print(f"    Action:   Download dataset (see datasets/DOWNLOAD_GUIDE.md)")
        elif "DOWNLOADED" in result["status"]:
            all_ready = False
            print(f"    Action:   Extract or download missing components")

        if result["preprocessed"]:
            print(f"    Preprocessed: YES")
            if verbose and result["details"]:
                for key, value in result["details"].items():
                    if isinstance(value, dict):
                        print(f"      {key}:")
                        for k, v in list(value.items())[:8]:
                            print(f"        {k}: {v}")
                    else:
                        print(f"      {key}: {value}")
        else:
            print(f"    Preprocessed: NO")

        total_images += result["images"]
        print()

    print("-" * 70)
    print(f"  Total images found: {total_images:,}")
    print()

    if all_ready:
        print("  Status: ALL DATASETS READY")
    else:
        print("  Status: SOME DATASETS INCOMPLETE")
        print("  Follow instructions in datasets/DOWNLOAD_GUIDE.md")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Verify all fashion datasets"
    )
    parser.add_argument("--verbose", action="store_true",
                        help="Show detailed statistics")
    args = parser.parse_args()

    cfg = load_config()
    ds_cfg = cfg.get("datasets", {})

    datasets_root = PROJECT_ROOT / "datasets"

    df2_root = datasets_root / ds_cfg.get("deepfashion2", {}).get("root", "DeepFashion2").replace("datasets/", "")
    fiq_root = datasets_root / "FashionIQ"
    pvt_root = datasets_root / "Polyvore"

    results = [
        verify_deepfashion2(df2_root, args.verbose),
        verify_fashioniq(fiq_root, args.verbose),
        verify_polyvore(pvt_root, args.verbose),
    ]

    print_verification(results, args.verbose)


if __name__ == "__main__":
    main()
