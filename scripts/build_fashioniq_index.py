#!/usr/bin/env python3
"""Build FAISS index for FashionIQ embeddings."""
import logging, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

import numpy as np
from src.indexing.faiss_index import FAISSIndex

emb_path = Path("embeddings/fashioniq/image_embeddings.npy")
meta_path = Path("embeddings/fashioniq/metadata.json")

embs = np.load(emb_path)
logging.info("Embeddings: %s", embs.shape)

with open(meta_path) as f:
    meta = json.load(f)
ids = meta["image_ids"]
cats = meta["categories"]
splits = meta["splits"]
captions = meta["captions"]

# Build metadata for FAISS
metadata = []
for iid, cat_list, split_list, cap_list in zip(ids, cats, splits, captions):
    metadata.append({
        "image_id": iid,
        "dataset": "fashioniq",
        "categories": cat_list,
        "splits": split_list,
        "captions": cap_list,
    })

# Build index
t0 = time.time()
index = FAISSIndex(embedding_dim=embs.shape[1], index_type="Flat")
index.build(embs, ids, metadata)
logging.info("Index built: %d vectors in %.1fs", index.size, time.time() - t0)

index.save(Path("embeddings/fashioniq/faiss"))
logging.info("Saved to embeddings/fashioniq/faiss/")

# Verify
query = embs[0]
r_ids, r_scores, _ = index.search(query, top_k=5)
logging.info("Self-match: %s score=%.4f ✅", r_ids[0], r_scores[0])
