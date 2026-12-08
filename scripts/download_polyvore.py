#!/usr/bin/env python3
"""Download Marqo/polyvore from Hugging Face and save images + metadata."""
import json, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

from datasets import load_dataset
from PIL import Image as PILImage

data_dir = Path.home() / "fashion-ai-project" / "datasets" / "Polyvore"
img_dir = data_dir / "images"
img_dir.mkdir(parents=True, exist_ok=True)

logging.info("Loading Marqo/polyvore dataset...")
t0 = time.time()
ds = load_dataset("Marqo/polyvore", split="data")
logging.info("Loaded %d rows in %.1fs", len(ds), time.time() - t0)

# Inspect one row
row0 = ds[0]
logging.info("Features: %s", list(row0.keys()))
logging.info("Sample: image=%s, category=%s, text=%s, item_ID=%s",
    type(row0["image"]).__name__, row0["category"],
    row0["text"][:80], row0["item_ID"])

# Save images and build metadata
metadata = []
t0 = time.time()
for i, row in enumerate(ds):
    item_id = row["item_ID"]
    img: PILImage.Image = row["image"]
    # Save image
    img_path = img_dir / f"{item_id}.jpg"
    if not img_path.exists():
        img = img.convert("RGB")
        img.save(img_path, "JPEG", quality=95)
    metadata.append({
        "item_id": item_id,
        "image_path": str(img_path),
        "category": row["category"],
        "text": row["text"],
    })
    if (i + 1) % 20000 == 0:
        logging.info("  %d/%d saved (%.1f img/s)", i + 1, len(ds), (i + 1) / (time.time() - t0))

elapsed = time.time() - t0
logging.info("Saved %d images in %.1fs (%.1f img/s)", len(metadata), elapsed, len(metadata)/elapsed)

meta_path = data_dir / "polyvore_marqo_metadata.json"
with open(meta_path, "w") as f:
    json.dump({"count": len(metadata), "items": metadata}, f)
logging.info("Metadata saved to %s", meta_path)
