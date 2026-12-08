#!/usr/bin/env python3
"""Comprehensive API test — all endpoints."""
import sys, json, time, urllib.request, urllib.error
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fashion-ai-project"))

BASE = "http://127.0.0.1:8001"

def req(method, path, data=None):
    url = f"{BASE}{path}"
    kwargs = {"headers": {"Content-Type": "application/json"}}
    if data is not None:
        kwargs["data"] = json.dumps(data).encode()
    r = urllib.request.Request(url, method=method, **kwargs)
    try:
        with urllib.request.urlopen(r) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}", "body": e.read().decode()[:200]}
    except Exception as e:
        return {"error": str(e)}

ok = fail = 0

# Health
h = req("GET", "/health")
print(f"  {h.get('status')} | GPU={h.get('gpu_available')} | datasets={h.get('loaded_datasets')}")
ok += 1 if h.get("status") == "ok" else (fail := fail + 1)

# Datasets
d = req("GET", "/datasets")
if isinstance(d, list) and len(d) == 3:
    for ds in d:
        print(f"  {ds['name']}: {ds['items']}")
    ok += 1
else:
    print(f"  FAIL: {d}")
    fail += 1

# Stats
s = req("GET", "/stats")
if s.get("total_items", 0) > 300000:
    print(f"  {s['total_items']} items, {s['total_datasets']} datasets")
    ok += 1
else:
    fail += 1

# Text search
r = req("POST", "/search/text", {"text": "blue dress", "top_k": 3})
if r.get("total_results", 0) > 0:
    print(f"  search/text: {r['total_results']} results ({r['query_time_ms']:.0f}ms)")
    ok += 1
else:
    print(f"  FAIL: {r.get('error', 'no results')}")
    fail += 1

# Recommend
rec = req("POST", "/recommend", {"item_id": "214181831_1", "dataset": "polyvore", "top_k": 3})
if rec.get("total_results", 0) > 0:
    print(f"  recommend: {rec['total_results']} results")
    ok += 1
else:
    print(f"  FAIL: {rec}")
    fail += 1

# Similar
sim = req("POST", "/similar", {"item_id": "015156", "dataset": "deepfashion2", "top_k": 3})
if sim.get("total_results", 0) > 0:
    print(f"  similar: {sim['total_results']} results")
    ok += 1
else:
    print(f"  FAIL: {sim}")
    fail += 1

# Outfit compatibility
comp = req("POST", "/outfit/compatibility", ["214181831_1", "214181831_2", "214181831_3"])
if "compatibility_score" in comp:
    print(f"  compatibility: {comp['compatibility_score']:.4f}")
    ok += 1
else:
    print(f"  FAIL: {comp}")
    fail += 1

# Outfit similar
osim = req("POST", "/outfit/similar?outfit_id=214181831&top_k=3", None)
if osim.get("total_results", 0) > 0:
    print(f"  outfit/similar: {osim['total_results']} results")
    ok += 1
else:
    print(f"  FAIL: {osim}")
    fail += 1

print(f"\n{'='*40}\n{ok}/{ok+fail} tests passed")
sys.exit(0 if fail == 0 else 1)
