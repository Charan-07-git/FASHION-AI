#!/usr/bin/env python3
"""Generate FashionIQ metadata — one record per image with captions, categories, splits."""
import logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

from src.datasets.fashioniq import generate_fashioniq_metadata
from src.config import get_config

cfg = get_config()
data_root = cfg.paths.fashioniq_root / "fashionIQ_dataset"
output_path = cfg.paths.fashioniq_metadata

logging.info("Generating FashionIQ metadata from %s", data_root)
t0 = time.time()
meta = generate_fashioniq_metadata(data_root, output_path)
elapsed = time.time() - t0

logging.info("Done in %.1fs — %d images, %d with captions", elapsed, meta["total_images"], meta["images_with_captions"])
logging.info("Categories: %s", meta["categories"])
logging.info("Splits: %s", meta["splits"])
