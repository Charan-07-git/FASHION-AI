import json, os

root = "datasets/FashionIQ/fashionIQ_dataset"

# Load all split files into a dict: image_id -> {categories, splits}
img_info = {}

for fname in os.listdir(f"{root}/image_splits"):
    if not fname.endswith(".json"):
        continue
    parts = fname.replace(".json","").split(".")
    cat, split = parts[1], parts[2]
    with open(f"{root}/image_splits/{fname}") as f:
        ids = json.load(f)
    for iid in ids:
        if iid not in img_info:
            img_info[iid] = {"categories": set(), "splits": set()}
        img_info[iid]["categories"].add(cat)
        img_info[iid]["splits"].add(split)

# Load all captions into a dict: image_id -> list of captions (as candidate)
img_captions = {}

for fname in os.listdir(f"{root}/captions"):
    if not fname.endswith(".json"):
        continue
    with open(f"{root}/captions/{fname}") as f:
        caps = json.load(f)
    for entry in caps:
        cand = entry.get("candidate", "")
        if cand:
            if cand not in img_captions:
                img_captions[cand] = set()
            img_captions[cand].update(entry.get("captions", []))

# Stats
print(f"Unique images in splits: {len(img_info)}")
print(f"Images with captions:    {len(img_captions)}")
print(f"Total images on disk:    {len([f for f in os.listdir(f'{root}/images') if f.endswith('.png')])}")

cat_counts = {}
for iid, info in img_info.items():
    for c in info["categories"]:
        cat_counts[c] = cat_counts.get(c, 0) + 1
print(f"\nCategory distribution (from splits):")
for c, n in sorted(cat_counts.items()):
    print(f"  {c}: {n}")

split_counts = {}
for iid, info in img_info.items():
    for s in info["splits"]:
        split_counts[s] = split_counts.get(s, 0) + 1
print(f"\nSplit distribution:")
for s, n in sorted(split_counts.items()):
    print(f"  {s}: {n}")

# Verify images exist
missing = [iid for iid in img_info if not os.path.exists(f"{root}/images/{iid}.png")]
print(f"\nMissing images: {len(missing)}")
if missing:
    print("  First 5 missing:", missing[:5])

dup_cats = sum(1 for v in img_info.values() if len(v["categories"]) > 1)
print(f"Images in multiple categories: {dup_cats}")
