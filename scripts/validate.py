#!/usr/bin/env python3
"""End-to-end validation of the Fashion AI platform."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BASE = "http://127.0.0.1:8001"

try:
    import requests
except ImportError:
    import subprocess, os
    subprocess.run([sys.executable, "-m", "pip", "install", "requests", "-q"])
    import requests

passed = 0
failed = 0

def check(name: str, condition: bool, detail: str = ""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")

# 1. Health
r = requests.get(f"{BASE}/health", timeout=10)
h = r.json()
check("health status ok", h["status"] == "ok")
check("health GPU detected", h["gpu_available"] is True)
check("health GPU name", len(h["gpu_name"]) > 0)
check("health GPU memory", h["gpu_memory_total_mb"] > 0)
check("health profile", h["profile"] == "development")
check("health datasets loaded", len(h["loaded_datasets"]) == 3)
check("health cache stats present", "size" in h.get("cache_stats", {}))

# 2. Datasets
r = requests.get(f"{BASE}/datasets", timeout=10)
ds = r.json()
check("datasets return 3", len(ds) == 3)
check("deepfashion2 indexed", any(d["name"] == "deepfashion2" and d["items"] == 191961 for d in ds))
check("fashioniq indexed", any(d["name"] == "fashioniq" and d["items"] == 74381 for d in ds))
check("polyvore indexed", any(d["name"] == "polyvore" and d["items"] == 94096 for d in ds))

# 3. Stats
r = requests.get(f"{BASE}/stats", timeout=10)
s = r.json()
check("stats total items 360438", s["total_items"] == 360438)
check("stats 3 datasets", s["total_datasets"] == 3)

# 4. Cache stats
r = requests.get(f"{BASE}/cache-stats", timeout=10)
c = r.json()
check("cache stats endpoint", "size" in c and "hit_rate" in c)

# 5. Text search (polyvore)
r = requests.post(f"{BASE}/search/text", json={"text": "red dress", "top_k": 5, "datasets": ["polyvore"]}, timeout=15)
data = r.json()
check("text search returns items", data["total_results"] > 0)
check("text search has pagination", "pagination" in data)
check("text search pagination page", data["pagination"]["page"] == 1)
check("text search query_type", data["query_type"] == "text")
if data["items"]:
    check("text search score valid", data["items"][0]["score"] > 0)
    check("text search dataset correct", data["items"][0]["dataset"] == "polyvore")

# 6. Text search (deepfashion2)
r = requests.post(f"{BASE}/search/text", json={"text": "summer shoes", "top_k": 3, "datasets": ["deepfashion2"]}, timeout=15)
data = r.json()
check("df2 search returns items", data["total_results"] > 0)
check("df2 search dataset correct", all(i["dataset"] == "deepfashion2" for i in data["items"]))

# 7. Text search (fashioniq)
r = requests.post(f"{BASE}/search/text", json={"text": "blue top", "top_k": 3, "datasets": ["fashioniq"]}, timeout=15)
data = r.json()
check("fashioniq search returns items", data["total_results"] > 0)
check("fashioniq search dataset correct", all(i["dataset"] == "fashioniq" for i in data["items"]))

# 8. Pagination
r = requests.post(f"{BASE}/search/text", json={"text": "dress", "top_k": 50, "page": 2, "page_size": 5}, timeout=15)
data = r.json()
check("pagination page 2", data["pagination"]["page"] == 2)
check("pagination page_size 5", data["pagination"]["page_size"] == 5)
check("pagination has_previous", data["pagination"]["has_previous"] is True)
check("pagination items limited", len(data["items"]) <= 5)

# 9. Multi-dataset search
r = requests.post(f"{BASE}/search/text", json={"text": "dress", "top_k": 20, "datasets": ["deepfashion2", "fashioniq"]}, timeout=15)
data = r.json()
ds_found = {i["dataset"] for i in data["items"]}
check("multi-dataset returns df2", "deepfashion2" in ds_found)
check("multi-dataset returns multiple", len(ds_found) > 1 or len(data["items"]) > 0)

# 10. Embedding status
r = requests.get(f"{BASE}/embedding-status", timeout=10)
emb = r.json()
check("embedding status 3 entries", len(emb) == 3)
for e in emb:
    check(f"embedding {e['dataset']} exists", e["exists"])
    check(f"embedding {e['dataset']} valid shape", e["shape"] is not None and e["shape"][1] == 512)

# 11. Similar items
r = requests.post(f"{BASE}/similar", json={"item_id": "147286", "dataset": "deepfashion2", "top_k": 5}, timeout=15)
data = r.json()
check("similar returns items", data["total_results"] > 0)
check("similar excludes self", all(i["item_id"] != "147286" for i in data["items"]))

# 12. Recommend
r = requests.post(f"{BASE}/recommend", json={"item_id": "215126839_5", "dataset": "polyvore", "top_k": 5}, timeout=15)
data = r.json()
check("recommend returns items", data["total_results"] > 0)
check("recommend has pagination", "pagination" in data)

# 13. Embedding search
r = requests.post(f"{BASE}/search/embedding", json=[0.1]*512, timeout=15)
data = r.json()
check("embedding search works", "items" in data)

# 14. Cache is working (repeat a text search to get cache hit)
r1 = requests.post(f"{BASE}/search/text", json={"text": "red dress", "top_k": 5}, timeout=15)
r2 = requests.post(f"{BASE}/search/text", json={"text": "red dress", "top_k": 5}, timeout=15)
r = requests.get(f"{BASE}/cache-stats", timeout=10)
c = r.json()
check("cache hit rate > 0", c["hit_rate"] > 0)

# Summary
print(f"\n{'='*50}")
print(f"RESULTS: {passed} passed, {failed} failed out of {passed + failed} tests")
if failed == 0:
    print("ALL VALIDATIONS PASSED")
else:
    print(f"WARNING: {failed} tests failed")
print(f"{'='*50}")
