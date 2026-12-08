#!/usr/bin/env python3
"""Generate Polyvore embeddings and build FAISS index."""
import json, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.polyvore import PolyvoreDataset
from src.models.clip_wrapper import CLIPModelWrapper
from src.indexing.faiss_index import FAISSIndex

# 1. Model
model = CLIPModelWrapper(use_fp16=True)
logging.info("Model loaded — dim=%d", model.embedding_dim)

# 2. Dataset
ds = PolyvoreDataset()
logging.info("Dataset loaded: %d items", len(ds))

# 3. DataLoader
_transform = model.preprocess
def collate_fn(batch):
    images = torch.stack([_transform(item["image"]) for item in batch])
    return {
        "image": images,
        "item_id": [item["item_id"] for item in batch],
        "category": [item["category"] for item in batch],
        "text": [item["text"] for item in batch],
    }

dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=6,
                collate_fn=collate_fn, drop_last=False)

# 4. Generate embeddings + metadata
all_ids = []
all_meta = []
all_embs = []

t_start = time.time()
for i, batch in enumerate(dl):
    images = batch["image"].to(model.device, dtype=model._dtype)
    emb = model.model.encode_image(images)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    emb = emb.detach().float().cpu().numpy()
    all_embs.append(emb)
    all_ids.extend(batch["item_id"])
    for c, t in zip(batch["category"], batch["text"]):
        all_meta.append({"category": c, "text": t, "dataset": "polyvore"})
    if (i + 1) % 500 == 0:
        rate = (i + 1) * dl.batch_size / (time.time() - t_start)
        logging.info("  batch %d | %d items | %.0f img/s", i + 1, (i + 1) * dl.batch_size, rate)

embs = np.concatenate(all_embs, axis=0)
elapsed = time.time() - t_start
logging.info("Embeddings generated: %s in %.1f min (%.0f img/s)", embs.shape, elapsed/60, embs.shape[0]/elapsed)

# Save raw embeddings
out_dir = Path("embeddings/polyvore")
out_dir.mkdir(parents=True, exist_ok=True)
np.save(out_dir / "image_embeddings.npy", embs)
with open(out_dir / "metadata.json", "w") as f:
    json.dump({"image_ids": all_ids, "metadata": all_meta}, f)
logging.info("Saved to %s", out_dir)

# 5. Build FAISS index
t0 = time.time()
index = FAISSIndex(embedding_dim=embs.shape[1], index_type="Flat")
index.build(embs, all_ids, all_meta)
logging.info("Index built: %d vectors in %.1fs", index.size, time.time() - t0)

index.save(out_dir / "faiss")
logging.info("FAISS index saved to %s/faiss", out_dir)

# Verify
query = embs[0]
r_ids, r_scores, _ = index.search(query, top_k=5)
logging.info("Self-match: %s score=%.4f", r_ids[0], r_scores[0])
