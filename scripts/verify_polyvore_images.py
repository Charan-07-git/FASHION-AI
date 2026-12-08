#!/usr/bin/env python3
"""Verify and repair corrupt Polyvore images."""
import json, logging, sys, time
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

from PIL import Image

data_dir = Path.home() / "fashion-ai-project" / "datasets" / "Polyvore"
img_dir = data_dir / "images"

# 1. Scan all images
logging.info("Scanning %s ...", img_dir)
all_images = list(img_dir.glob("*.jpg"))
total = len(all_images)
corrupt = []
small = []

for p in all_images:
    size = p.stat().st_size
    if size == 0:
        corrupt.append(p)
    elif size < 1000:
        small.append(p)

logging.info("Total: %d, zero-byte: %d, <1KB: %d", total, len(corrupt), len(small))

# 2. Try opening each small file
bad = []
for p in small:
    try:
        img = Image.open(p)
        img.load()
    except Exception:
        bad.append(p)

logging.info("Unopenable: %d / %d small files", len(bad), len(small))

# 3. Check against Marqo/polyvore to see if they were valid originally
logging.info("Checking against Hugging Face source...")
from datasets import load_dataset
ds = load_dataset("Marqo/polyvore", split="data")

bad_ids = {p.stem for p in corrupt + bad}
logging.info("Bad image IDs from scan: %d", len(bad_ids))

# Verify these items exist in the source dataset
source_valid = 0
source_stub = 0
for row in ds:
    iid = row["item_ID"]
    if iid in bad_ids:
        img = row["image"]
        if img and img.size[0] > 10:
            source_valid += 1
        else:
            source_stub += 1

logging.info("Source: %d valid, %d stubs", source_valid, source_stub)

# 4. Re-download bad images
if source_valid > 0:
    logging.info("Re-downloading %d missing/corrupt images...", source_valid)
    saved = 0
    t0 = time.time()
    for row in ds:
        iid = row["item_ID"]
        if iid in bad_ids:
            img = row["image"]
            if img and img.size[0] > 10:
                img = img.convert("RGB")
                img.save(img_dir / f"{iid}.jpg", "JPEG", quality=95)
                saved += 1
        if saved % 1000 == 0 and saved > 0:
            logging.info("  re-saved %d/%d images", saved, source_valid)
    logging.info("Re-saved %d images in %.1fs", saved, time.time() - t0)

# 5. Final count
final_total = sum(1 for _ in img_dir.glob("*.jpg"))
final_valid = 0
for p in img_dir.glob("*.jpg"):
    try:
        img = Image.open(p)
        img.load()
        final_valid += 1
    except Exception:
        pass
logging.info("Final: %d images, %d valid, %d corrupt", final_total, final_valid, final_total - final_valid)
