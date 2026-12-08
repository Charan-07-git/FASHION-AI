#!/usr/bin/env python3
"""Rebuild FAISS index and verify search quality."""
import logging, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

from src.indexing.faiss_index import FAISSIndex
import numpy as np

embs = np.load("embeddings/image_embeddings.npy")
logging.info("Embeddings: %s, min=%.4f max=%.4f", embs.shape, embs.min(), embs.max())

with open("embeddings/image_item_ids.json") as f:
    ids = json.load(f)
with open("embeddings/image_metadata.json") as f:
    meta = json.load(f)

# Rebuild with explicit normalization
t0 = time.time()
index = FAISSIndex(embedding_dim=embs.shape[1], index_type="Flat")  # increased nprobe
index.build(embs, ids, meta)
logging.info("Index built: %d vectors in %.1fs (nprobe=%d)", index.size, time.time() - t0, index.nprobe)

# Verify: search for the same image — should return it at position 0 with score ~1.0
query = embs[0]
r_ids, r_scores, _ = index.search(query, top_k=10)
logging.info("Query 000001 (same image search):")
for iid, sc in zip(r_ids, r_scores):
    mark = " ← SAME" if iid == "000001" else ""
    logging.info("  %s: %.4f%s", iid, sc, mark)

# Verify top-1 is the query itself
if r_ids[0] == "000001" and r_scores[0] > 0.99:
    logging.info("✅ Self-match verified: score=%.4f", r_scores[0])
else:
    logging.warning("⚠️  Self-match issue: id=%s score=%.4f", r_ids[0], r_scores[0])

# Save
index.save(Path("embeddings/faiss"))
logging.info("Index saved to embeddings/faiss/")
