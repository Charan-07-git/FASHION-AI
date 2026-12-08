#!/usr/bin/env python3
"""Re-embed new Polyvore images and combine with existing embeddings."""
import json, time, sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.clip_wrapper import CLIPModelWrapper

data_dir = Path.home() / "fashion-ai-project"
emb_dir = data_dir / "embeddings" / "polyvore"
meta_path = data_dir / "datasets" / "Polyvore" / "polyvore_marqo_metadata.json"
img_dir = data_dir / "datasets" / "Polyvore" / "images"

old = np.load(str(emb_dir / "image_embeddings.npy"))
old_ids_arr = np.load(str(emb_dir / "item_ids.npy"))
old_ids_set = set(old_ids_arr.tolist())

all_ids = set(p.stem for p in img_dir.glob("*.jpg"))
new_ids = sorted(all_ids - old_ids_set)
print(f"Old: {old.shape}, new items: {len(new_ids)}")

if not new_ids:
    print("Nothing to do.")
    sys.exit(0)

model = CLIPModelWrapper()
import torch
from PIL import Image

batch_size = 128
embeddings = []
t0 = time.time()
for i in range(0, len(new_ids), batch_size):
    batch = new_ids[i : i + batch_size]
    images = []
    for fid in batch:
        path = img_dir / f"{fid}.jpg"
        if path.exists():
            try:
                images.append(Image.open(path).convert("RGB"))
            except Exception:
                pass
    if not images:
        continue
    emb = model.encode_images(images)
    embeddings.append(emb)
    if (i // batch_size) % 10 == 0:
        print(f"  {i}/{len(new_ids)} ({time.time()-t0:.1f}s)")

new_emb = np.concatenate(embeddings, axis=0) if embeddings else np.zeros((0, 512), dtype=np.float32)
combined = np.concatenate([old, new_emb], axis=0).astype(np.float32)
all_ids_sorted = np.array(sorted(all_ids))
np.save(str(emb_dir / "image_embeddings.npy"), combined)
np.save(str(emb_dir / "item_ids.npy"), all_ids_sorted)
print(f"Saved {len(all_ids_sorted)} items ({combined.shape}) in {time.time()-t0:.1f}s")
