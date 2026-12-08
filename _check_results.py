import urllib.request, json
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:8001/search/text",
    data=json.dumps({"text": "red dress"}).encode(),
    headers={"Content-Type": "application/json"}
))
d = json.loads(r.read())
print(f"Items returned: {len(d['items'])}")
print(f"Total results: {d['total_results']}")
print(f"Page size: {d['pagination']['page_size']}")
