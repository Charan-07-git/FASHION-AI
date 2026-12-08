#!/usr/bin/env python3
"""Generate FashionIQ image embeddings using existing CLIP pipeline."""
import logging, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import get_config
from src.datasets.fashioniq import FashionIQDataset
from src.models.clip_wrapper import CLIPModelWrapper

cfg = get_config()
output_dir = Path("embeddings/fashioniq")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Model
model = CLIPModelWrapper(
    model_name=cfg.model.clip_model,
    pretrained=cfg.model.clip_pretrained,
    use_fp16=True,
)
logging.info("Model loaded — dim=%d", model.embedding_dim)

# 2. Dataset (all images)
ds = FashionIQDataset()
logging.info("Dataset loaded: %d images", len(ds))

# 3. DataLoader with collate
_transform = model.preprocess
def collate_fn(batch):
    images = torch.stack([_transform(item["image"]) for item in batch])
    return {
        "image": images,
        "image_id": [item["image_id"] for item in batch],
        "captions": [item.get("captions", []) for item in batch],
        "categories": [item.get("categories", []) for item in batch],
        "splits": [item.get("splits", []) for item in batch],
    }

dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=6,
                collate_fn=collate_fn, drop_last=False)

# 4. Generate embeddings (incremental, write chunks)
all_ids = []
all_cats = []
all_splits = []
all_captions = []
chunk_files = []
total = 0
t_start = time.time()
chunk_idx = 0

for batch in dl:
    images = batch["image"].to(model.device, dtype=model._dtype)
    emb = model.model.encode_image(images)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    emb = emb.detach().float().cpu().numpy()

    chunk_path = output_dir / f"emb_chunk_{chunk_idx:06d}.npy"
    np.save(chunk_path, emb)
    chunk_files.append(chunk_path)

    all_ids.extend(batch["image_id"])
    all_cats.extend(batch["categories"])
    all_splits.extend(batch["splits"])
    all_captions.extend(batch["captions"])

    total += len(batch["image_id"])
    chunk_idx += 1

    if chunk_idx % 500 == 0:
        elapsed = time.time() - t_start
        rate = total / max(elapsed, 1e-6)
        logging.info("  chunk %d | processed %d | %.1f img/s", chunk_idx, total, rate)

# 5. Merge chunks
logging.info("Merging %d chunks...", len(chunk_files))
all_embs = np.concatenate([np.load(f) for f in chunk_files], axis=0)
for f in chunk_files:
    f.unlink(missing_ok=True)

np.save(output_dir / "image_embeddings.npy", all_embs)

meta = {
    "image_ids": all_ids,
    "categories": all_cats,
    "splits": all_splits,
    "captions": all_captions,
}
with open(output_dir / "metadata.json", "w") as f:
    json.dump(meta, f)

elapsed = time.time() - t_start
logging.info("Done — %d images, %.1f min, %.1f img/s", total, elapsed/60, total/elapsed)
logging.info("Saved to %s", output_dir)
