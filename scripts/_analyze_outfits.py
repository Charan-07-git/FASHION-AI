#!/usr/bin/env python3
"""Analyze Polyvore outfit graph structure."""
import json
from collections import Counter, defaultdict
from pathlib import Path

base = Path.home() / "fashion-ai-project" / "datasets" / "Polyvore"

with open(base / "train_no_dup.json") as f:
    train = json.load(f)
with open(base / "valid_no_dup.json") as f:
    valid = json.load(f)
with open(base / "test_no_dup.json") as f:
    test = json.load(f)

print(f"Train: {len(train)}, Valid: {len(valid)}, Test: {len(test)}")

sample = train[0]
print(f"Keys: {list(sample.keys())}")
print(f"set_id: {sample['set_id']}")
item = sample["items"][0]
print(f"Item: index={item['index']} categoryid={item['categoryid']} name={item['name']}")

# Build item → outfit mapping
item_to_outfit = {}
outfit_to_items = {}
all_outfits = train + valid + test
for outfit in all_outfits:
    sid = str(outfit["set_id"])
    item_ids = []
    for it in outfit["items"]:
        iid = f"{sid}_{it['index']}"
        item_to_outfit[iid] = sid
        item_ids.append(iid)
    outfit_to_items[sid] = item_ids

print(f"\nTotal outfits: {len(all_outfits)}")
print(f"Unique items in outfit graph: {len(item_to_outfit)}")
print(f"Avg items per outfit: {sum(len(v) for v in outfit_to_items.values())/len(outfit_to_items):.1f}")

# Categories
with open(base / "category_id.txt") as f:
    cat_map = {}
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            cat_map[int(parts[0])] = " ".join(parts[1:])

cats = Counter()
for outfit in all_outfits:
    for it in outfit["items"]:
        cats[cat_map.get(it["categoryid"], str(it["categoryid"]))] += 1

print(f"\nCategory distribution (top 20):")
for cat, cnt in cats.most_common(20):
    print(f"  {cat}: {cnt}")

# Compatibility labels
compat = []
with open(base / "fashion_compatibility_prediction.txt") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            compat.append({"label": int(parts[0]), "items": parts[1:]})
print(f"\nCompatibility labels: {len(compat)}")
print(f"  Compatible (1): {sum(1 for c in compat if c['label']==1)}")
print(f"  Incompatible (0): {sum(1 for c in compat if c['label']==0)}")

# FITB
with open(base / "fill_in_blank_test.json") as f:
    fitb = json.load(f)
print(f"\nFITB questions: {len(fitb)}")
print(f"Sample: {json.dumps(fitb[0], indent=2)[:400]}")
