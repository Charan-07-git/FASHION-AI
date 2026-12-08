#!/usr/bin/env python3
"""Inspect Polyvore image references."""
import json
from pathlib import Path
from collections import Counter

data_dir = Path.home() / "fashion-ai-project" / "datasets" / "Polyvore"
with open(data_dir / "train_no_dup.json") as f:
    data = json.load(f)

item = data[0]["items"][0]
print("Sample item keys:", list(item.keys()))
print("Sample item:", json.dumps(item, indent=2))
print("Set image field:", data[0].get("image", "N/A")[:120] if isinstance(data[0].get("image"), str) else data[0].get("image"))

urls = set()
img_ids = set()
cat_ids = Counter()
total_items = 0
for outfit in data:
    for item in outfit["items"]:
        total_items += 1
        img = item.get("image", "")
        if isinstance(img, str):
            if img.startswith("http") or img.startswith("//"):
                urls.add(img.split("/")[-1].split("?")[0])
            else:
                img_ids.add(img)
        cat_ids[item.get("categoryid", "unknown")] += 1

print(f"Items: {total_items}")
print(f"URLs: {len(urls)}")
print(f"Image IDs: {len(img_ids)}")
print(f"Most common category IDs: {cat_ids.most_common(10)}")
