# Autonomous Cross-Modal Fashion Retrieval Using Vision-Language Foundation Models

A cross-modal fashion retrieval framework that matches fashion items from **textual descriptions**,
**hand-drawn sketches**, and **real-world images** using a shared vision-language embedding space
(OpenCLIP ViT-B-32) and FAISS vector search over **360,438** products from three fashion corpora.

The system is fully end-to-end: embeddings are generated offline, stored in FAISS indexes, served by a
FastAPI backend, and consumed by a responsive React frontend. All search results, similarity scores,
and images are real (computed at query time from the indexed corpora).

---

## 1. Objective

> Create a cross-modal retrieval framework capable of matching fashion items from textual
> descriptions, sketches, and real-world images.

Expected components:

- Vision-language retrieval model (OpenCLIP ViT-B-32)
- Multimodal fashion embedding framework (one shared, L2-normalized embedding space)
- Real-time semantic search (text, image, sketch, and text+image queries)
- Personalized-ish discovery via similar-item and outfit-graph recommendation features

---

## 2. Highlights (verified)

- **4 search modes**: Text, Image, Sketch, and Multimodal (text + image).
- **Browser-local wishlist**: save any result with a heart, persisted in `localStorage` (newest first,
  capped at 200 entries, synced across tabs) — no account, no backend storage.
- **Real retrieval**: OpenCLIP encodes every query; FAISS (FlatIP, cosine) returns real matches with
  genuine cosine-similarity scores.
- **3 datasets, 1 index space**: DeepFashion2 (191,961), FashionIQ (74,381), Polyvore (94,096) are
  searched together and merged into a single cross-dataset ranking.
- **Outfit intelligence**: outfit-graph based compatible-item recommendations, outfit compatibility
  scoring, fill-in-the-blank, and similar-outfit retrieval.
- **Hardened API**: standardized error bodies, upload limits, path-traversal protection, CORS, LRU
  response cache, request timing, structured logging, `/health` and `/stats` endpoints.
- **Tested**: 12/12 Playwright E2E tests green (real API paths), `npm run build` clean.

---

## 3. Architecture

```
                         ┌──────────────────────────────────────────┐
                         │            OFFLINE (indexing)            │
                         │  datasets → preprocess → CLIP embed →    │
                         │  L2-normalize → FAISS FlatIP index +     │
                         │  metadata (pickle/json)                  │
                         └──────────────────────────────────────────┘
                    raw embeddings (199+152+192 MB) + index.faiss files
                                         │
                                         ▼
                    ┌──────────────────────────────────────────────┐
                    │         FastAPI backend (:8000)              │
                    │  CLIPModelWrapper (encode text|image)        │
                    │  SemanticSearchEngine (merge + re-rank)      │
                    │  RecommendationService (Polyvore graph)      │
                    │  LRU cache · monitoring · error handlers     │
                    └──────────────────────────────────────────────┘
                                         ▲
              JSON  (search results, scores, metadata, image URLs)
                                         │
                    ┌──────────────────────────────────────────────┐
                    │  React + Vite + Tailwind frontend (:5173)    │
                    │  Text / Image / Sketch / Multimodal modes    │
                    │  Filters · pagination · similar/outfit links │
                    └──────────────────────────────────────────────┘
```

**Key idea — a shared embedding space.** One `CLIPModelWrapper` produces both text and image
embeddings with the same model, L2-normalized to unit length. Because text, photos, and sketches are
all mapped into this single space, every modality can be treated as a query vector and compared with
the same cosine metric against every indexed product.

- Model: `open_clip` `ViT-B-32`, pretrained `laion2b_s34b_b79k`
- Embedding dimension: **512**
- Metric: **cosine similarity** (equals inner product for unit vectors, so FAISS `IndexFlatIP` is exact)
- Search merge: per-index `top_k` pool → per-dataset score normalization → configurable weights →
  optional round-robin cap (`backend/app/services/search_service.py::_balance_datasets`)

---

## 4. Repository layout

```
fashion-ai-project/
├── backend/                  FastAPI application (serving + outfit intelligence)
│   ├── app/api/routes/       search, recommend, datasets, images, upload, health
│   ├── app/core/             config (env-driven), middleware, monitoring, exceptions
│   ├── app/schemas/          pydantic request/response models
│   ├── app/services/         search_service (retrieval), recommendation_service (outfit graph)
│   └── app/utils/            image decode/validation, sketch preprocessing
├── src/                      model + retrieval library
│   ├── models/clip_wrapper.py    OpenCLIP text/image encoders
│   ├── embeddings/generator.py   batch + checkpoint/resume + incremental embedding gen
│   ├── indexing/faiss_index.py   build/add/search/save/load FAISS + metadata
│   ├── retrieval/search.py       SemanticSearchEngine (multi-dataset merge + re-rank)
│   ├── retrieval/outfit_graph.py Polyvore outfit graph (co-occurrence, compat, FITB)
│   └── datasets/                DeepFashion2 / FashionIQ / Polyvore loaders
├── embeddings/               generated embeddings + built FAISS indexes (per dataset)
├── datasets/                 DeepFashion2 / FashionIQ / Polyvore (images + annotations)
├── data/                     preprocessed metadata JSON + uploads
├── configs/config.yaml       model/embedding/faiss/search settings
├── scripts/                  preprocessing, embedding generation, index build, verification
├── frontend/                 React + TypeScript + Vite app + Playwright E2E tests
└── requirements.txt / setup.sh / setup.bat
```

---

## 5. Datasets

| Dataset | Type | Indexed items | Embeddings | Index |
|---|---|---|---|---|
| DeepFashion2 | images + category annotations | 191,961 | `embeddings/image_embeddings.npy` | `embeddings/faiss/` |
| FashionIQ | images + relative captions + categories | 74,381 | `embeddings/fashioniq/image_embeddings.npy` | `embeddings/fashioniq/faiss/` |
| Polyvore | outfit sets + items + compatibility labels | 94,096 | `embeddings/polyvore/image_embeddings.npy` | `embeddings/polyvore/faiss/` |

Download/extraction instructions are in `datasets/DOWNLOAD_GUIDE.md`. Verify current state with:

```bash
python scripts/verify_datasets.py
```

> Note: FashionIQ captions are stored as metadata on their items but are not yet used for retrieval
> ranking (see "Known limitations").

---

## 6. Retrieval pipeline

### Text search
User text → `encode_text` → normalized 512-d vector → search all indices → merge + re-rank.

### Image search
Uploaded image → validated/decode (`decode_image`) → `encode_image` → same FAISS pipeline.

### Sketch search
The sketch is normalized by `preprocess_sketch`: grayscale → stroke-polarity detection →
binarization → crop to stroke bounding box → center on a white 512×512 canvas. It is then passed
through the **same image encoder** as a real photo — no separate sketch model.

### Multimodal (text + image)
```python
fused = text_emb * text_weight + image_emb * (1 - text_weight)  # text_weight = 0.5 in the UI
fused = fused / ||fused||
```
Both inputs already live in the shared CLIP space, so this is a valid late-fusion linear combination
kept on the cosine metric.

### Cross-dataset ranking
`SemanticSearchEngine._search_all` queries each loaded index with `top_k` and concatenates results;
`_balance_datasets` then normalizes scores per dataset, applies dataset weights, optionally caps per
dataset, and re-sorts globally — so all three corpora contribute to one ranked list with a single
`score_meaning = "cosine_similarity"`.

### Outfit / recommendation features
The Polyvore outfit graph (`src/retrieval/outfit_graph.py`) is loaded from `train_no_dup.json`,
`valid_no_dup.json`, `test_no_dup.json` and powers:

- `/recommend` — co-occurrence + category-diversity candidates, boosted by direct CLIP visual
  similarity (`visual_score`, hybrid score).
- `/outfit/compatibility` — graph co-occurrence coverage + mean pairwise visual similarity.
- `/outfit/fill-in-the-blank` — mean item-embedding query ranked against candidates.
- `/outfit/similar` — category-Jaccard + mean-embedding visual similarity across outfits.

---

## 7. Backend API

Base URL: `http://127.0.0.1:8001` (Swagger at `/docs`).

| Method | Path | Purpose |
|---|---|---|
| POST | `/search/text` | JSON `{text, top_k, page, page_size, datasets}` text→image retrieval |
| POST | `/search/image` | multipart `file` image→image retrieval |
| POST | `/search/sketch` | multipart `file` sketch→image retrieval |
| POST | `/search/multimodal` | multipart `file` + `text` (+ `text_weight`) fused retrieval |
| POST | `/search/embedding` | search with a raw 512-d vector |
| POST | `/similar` | similar items within a dataset for an item |
| POST | `/recommend` | outfit-compatible items from the Polyvore graph |
| POST | `/outfit/compatibility` | score a set of items as an outfit |
| POST | `/outfit/fill-in-the-blank` | rank answer items given a partial outfit |
| POST | `/outfit/similar` | similar outfits by id |
| GET | `/images/{dataset}/{item_id}` | serve a real dataset image |
| POST | `/upload` | validate + store an uploaded image |
| GET | `/stats` `/datasets` `/embedding-status` `/health` `/cache-stats` | system status |
| GET | `/openapi.json` | OpenAPI schema |

Response shape: `{items, pagination, query_time_ms, query_type, total_results, score_meaning}` where
`items[].score` is **cosine similarity** and `items[].metadata` carries category/colour/text/source
fields for display.

Frontend networking: the dev server proxies `/api` and `/images` to `127.0.0.1:8001`; when the app is
opened at `127.0.0.1`, search calls go straight to `:8001`.

---

## 8. Quick start

Prerequisites: Python 3.10+, a Python venv with `requirements.txt` installed, Node.js 18+.

### Backend

```bash
cd backend
# (from the project root, a venv already contains torch/open_clip/faiss-cpu/fastapi)
../venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

On startup the backend loads the CLIP model and all three FAISS indexes (≈30 s cold start on CPU),
then serves `http://127.0.0.1:8001`. Confirm:

```bash
curl http://127.0.0.1:8001/health   # → {"status":"ok", "loaded_datasets":["deepfashion2","fashioniq","polyvore"], ...}
```

### Frontend

```bash
cd frontend
npm install
npm run dev        # → http://127.0.0.1:5174
```

**Wishlist (browser-only).** Results carry a heart button; saved items appear in the **Wishlist** tab and
are stored under the `fashionWishlist.v1` `localStorage` key. Nothing is sent to the backend, so the
wishlist works offline and survives reloads. Metadata is trimmed to display fields before storage, entries
are capped at 200 (oldest evicted), and a `storage` listener keeps multiple tabs in sync.

### Setup from scratch

`setup.sh` (Linux) and `setup.bat` (Windows) create the venv and install `requirements.txt`. Dataset
download/extraction is documented in `datasets/DOWNLOAD_GUIDE.md`.

---

## 9. Indexing pipeline (regeneration)

Everything below is precomputed and shipped in `embeddings/`. Regenerating indexes is **optional** and
slow (hours) — it is only needed if you change the model, preprocessing, or add data.

```bash
# 1. Preprocess metadata
python scripts/preprocess_deepfashion2.py                # → data/deepfashion2_metadata.json
python scripts/generate_fashioniq_metadata.py            # → data/fashioniq_metadata.json

# 2. Generate embeddings (checkpoint/resume or incremental/chunked)
python scripts/run_embeddings.py                         # DeepFashion2 → embeddings/image_embeddings.npy
python scripts/generate_fashioniq_embeddings.py          # FashionIQ   → embeddings/fashioniq/
python scripts/run_polyvore_embeddings.py                # Polyvore    → embeddings/polyvore/

# 3. Build FAISS indexes (FlatIP; build_index.py demonstrates the IVF variant)
python scripts/build_index.py                            # → embeddings/faiss/
python scripts/build_fashioniq_index.py                  # → embeddings/fashioniq/faiss/
python scripts/run_polyvore_embeddings.py                # also builds the Polyvore index

# 4. Verify self-match sanity (top-1 == query id, score > 0.99)
python scripts/rebuild_index.py
```

Embedding generation supports **checkpoint/resume** (resumable at 5,000-item checkpoints) and an
**incremental chunked path** (`EmbeddingGenerator.generate_incremental` writes each batch to disk and
merges). `FAISSIndex.add()` can append vectors to an existing index; after adding, persist with
`save()`.

---

## 10. Testing

```bash
cd frontend
npx playwright test --reporter=list   # 12 tests, real API, exit 0 (currently 12/12 passing)
npm run build                         # tsc -b + vite build, clean
```

Covered: home + live index stats, mode switching, text/image/sketch/multimodal searching against the
real backend, empty-query hints, category-filter empty state, pagination, upload error surfacing, and
similar-item deep links.

---

## 11. Performance (measured on this machine, CPU)

Measured live against the running backend (cold queries; cache disabled via distinct query texts).
Times are end-to-end wall time for one request including model inference.

| Operation | End-to-end |
|---|---|
| Backend cold start (model + 3 indexes) | ~33 s |
| Text search (360k products) | 130–220 ms |
| Text search (LRU-cached) | ~2 ms |
| Image search | ~180 ms |
| Sketch search | ~150 ms |
| Multimodal (text+image) | ~225 ms |
| Similar items | ~275 ms |
| Outfit recommend | ~1,000 ms |
| Image serve | ~7 ms |

All FAISS index searches are exact (FlatIP). The `src` pipeline also supports IVF (see
`build_index.py`) and GPU flags for scaling to larger corpora.

---

## 12. Suggested demonstration flow (≈6 minutes)

1. Home page — explain model + shared embedding space.
2. Statistics tab — 3 datasets, 360,438 items, FlatIP, cosine metric (values are live).
3. Text: "red party dress" → ranked results across datasets with real scores.
4. Image: upload a phone photo → image→image search.
5. Sketch: draw a dress → sketch→image search.
6. Multimodal: image + "black sleeveless dress".
7. Category / dataset filters + pagination.
8. "Similar" on any card → `/similar` deep link; "Outfit" on a Polyvore card → `/recommend`.

---

## 13. Known limitations (honest)

- **FashionIQ captions are not (yet) retrieval features.** Images are fully indexed and searchable,
  and captions are stored in metadata, but caption-driven / composed retrieval is not implemented —
  text search uses the CLIP text encoder on the user's query only.
- **Metadata does not affect ranking.** Category filtering is a client-side post-filter of the
  current result page; dataset filtering affects text-mode server-side. Gender/colour/landmarks/
  boxes are not indexed as ranking signals.
- **No personalization.** The browser search-history line is display-only and never affects ranking
  or recommendations.
- **Flat index + RAM.** Exact FlatIP holds ~740 MB of vectors in memory; beyond ~1M items you should
  switch to the IVF/HNSW path and/or GPU.
- **Outfit features are API-complete but the UI exposes only `/recommend`** (compatibility,
  fill-in-the-blank, and similar outfits are currently API-only).
- `query_time_ms` is reported as `0.0` for multimodal/similar/recommend (timing not captured there);
  `/similar` reloads its raw embedding matrix per call.

---

## 14. Tech stack

| Layer | Technology |
|---|---|
| Model | OpenCLIP `ViT-B-32` / `laion2b_s34b_b79k` |
| Vector store | FAISS (`IndexFlatIP`, cosine) |
| Backend | FastAPI + uvicorn, pydantic v2, Pillow, numpy |
| Frontend | React 19 + TypeScript + Vite + Tailwind CSS v4 |
| E2E tests | Playwright (chromium) |
| Data | DeepFashion2, FashionIQ, Polyvore Outfits |