#!/usr/bin/env python3
"""Build FAISS index from generated embeddings."""
import logging, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

from src.indexing.faiss_index import FAISSIndex
import numpy as np

emb_path = Path("embeddings/image_embeddings.npy")
ids_path = Path("embeddings/image_item_ids.json")
meta_path = Path("embeddings/image_metadata.json")

logging.info("Loading embeddings from %s", emb_path)
embs = np.load(emb_path)
logging.info("Embeddings shape: %s", embs.shape)

with open(ids_path) as f:
    ids = json.load(f)
logging.info("Item IDs: %d", len(ids))

with open(meta_path) as f:
    meta = json.load(f)
logging.info("Metadata records: %d", len(meta))

t0 = time.time()
index = FAISSIndex(embedding_dim=embs.shape[1], index_type="IVF100,Flat", nprobe=10)
index.build(embs, ids, meta)
elapsed = time.time() - t0
logging.info("Index built: %d vectors in %.1fs", index.size, elapsed)

index.save(Path("embeddings/faiss"))
logging.info("Index saved to embeddings/faiss/")

# Quick test
query = embs[0]
result_ids, scores, _ = index.search(query, top_k=5)
logging.info("Sample query result:")
for iid, sc in zip(result_ids, scores):
    logging.info("  %s: %.4f", iid, sc)
