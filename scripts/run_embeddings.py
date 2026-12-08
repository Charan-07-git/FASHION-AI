#!/usr/bin/env python3
"""Generate embeddings for all DeepFashion2 images with progress logging."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)

logging.info("Starting full embedding generation")

from src.datasets.deepfashion2 import DeepFashion2Dataset
from src.embeddings.generator import EmbeddingGenerator

ds = DeepFashion2Dataset()
logging.info("Dataset loaded: %d images", len(ds))

gen = EmbeddingGenerator(dataset=ds, num_workers=4)
logging.info("Generator ready — batch_size=%d, workers=%d", gen.batch_size, gen.num_workers)

path = gen.generate_incremental(batch_size=64)
logging.info("Embeddings saved to %s", path)
