# PROJECT COMPLETE AUDIT

**Project:** *Autonomous Cross-Modal Fashion Retrieval Using Vision-Language Foundation Models*

**Repository:** `\\wsl$\Ubuntu-24.04\home\charancherry\fashion-ai-project`
(WSL path: `/home/charancherry/fashion-ai-project`)

**Audit date:** 2026-12-08

**Audit type:** Read-only, evidence-based audit of source code, configuration, datasets, indexes, runtime API behaviour, and tests.

**Auditor's verdict:** **A working, demonstrable retrieval prototype with real data and real runtime behaviour. It is not yet an evaluated research contribution.** The core cross-modal retrieval works; the engineering is stronger than the ML science. Several README claims are stale, and two dataset/reporting scripts are out of date. These are fixable, but they must be corrected before a college evaluation or viva.

> **Read-only declaration.** No existing project source file, configuration file, dataset, embedding, or index was modified. This report is the only file created inside the project. Temporary audit scripts were written to `/tmp` inside WSL and are not part of the repository. Runtime checks were read-only `GET` requests and non-mutating search/score `POST` requests.

---

## Table of contents

0. [Executive summary](#0-executive-summary)
1. [Project overview](#1-project-overview)
2. [Problem statement](#2-problem-statement)
3. [Objectives: stated vs implemented](#3-objectives-stated-vs-implemented)
4. [Technology stack](#4-technology-stack)
5. [System architecture](#5-system-architecture)
6. [Feature audit](#6-feature-audit)
7. [AI/ML methodology](#7-aiml-methodology)
8. [Datasets, embeddings, and indexes](#8-datasets-embeddings-and-indexes)
9. [Implementation progress](#9-implementation-progress)
10. [Testing and verification](#10-testing-and-verification)
11. [Literature survey](#11-literature-survey)
12. [Comparison with existing work](#12-comparison-with-existing-work)
13. [Limitations and risk register](#13-limitations-and-risk-register)
14. [Viva preparation](#14-viva-preparation)
15. [Demonstration plan](#15-demonstration-plan)
16. [Next tasks and roadmap](#16-next-tasks-and-roadmap)
17. [Final deliverables checklist](#17-final-deliverables-checklist)
18. [Appendix A: README claim reconciliation](#appendix-a-readme-claim-reconciliation)
19. [Appendix B: Evidence index](#appendix-b-evidence-index)
20. [Appendix C: Commands run and observed results](#appendix-c-commands-run-and-observed-results)

---

## 0. Executive summary

### What is genuinely working

| Finding | Evidence |
|---|---|
| End-to-end retrieval runs on real data | Live `POST /search/text`, `/search/image`, `/search/sketch`, `/search/multimodal` returned real items and real cosine scores. |
| 360,438 products are indexed | `/stats` returned `deepfashion2` 191,961 + `fashioniq` 74,381 + `polyvore` 94,096. |
| Embeddings are real and correctly shaped | `/embedding-status` returned `[191961,512]`, `[74381,512]`, `[94096,512]`. |
| Model is a real OpenCLIP model | `src/models/clip_wrapper.py` loads `ViT-B-32` / `laion2b_s34b_b79k`, 512-D, L2-normalised. |
| FAISS index is exact cosine search | `src/indexing/faiss_index.py` uses `faiss.IndexFlatIP` on L2-normalised vectors. |
| The UI is complete and polished | Four search modes, cards, scores, preview modal, history, stats dashboard, deep links. |
| API hardening exists | Standardised errors, upload limits, path-traversal checks, CORS, cache, timing middleware, GPU stats. |
| Playwright suite is substantial | `frontend/e2e/ui.spec.ts` contains 15 tests covering all four modes, pagination, errors, deep links, and preview. |

### What is not supported by evidence

| Gap | Why it matters |
|---|---|
| No model training or fine-tuning | The system uses off-the-shelf OpenCLIP. There is no loss, optimizer, training loop, or checkpoint for a fashion-specific model. |
| No quantitative retrieval evaluation | No Recall@K, mAP, nDCG, MRR, or human evaluation is implemented or reported. |
| No ablation study | There is no experiment isolating the effect of metadata filters, floors, dataset merging, or multimodal fusion. |
| No documented novelty | The system combines known components; it does not propose or validate a new retrieval method. |
| No evaluation dataset with relevance labels | Retrieval quality is asserted from visual inspection, not measured. |
| No backend automated test suite | Validation is a script (`scripts/validate.py`) plus Playwright E2E; there are no pytest unit/integration tests. |
| No CI, Docker, or reproducible deployment | No `.github/`, no Dockerfile, no lockfile for Python dependencies. |

### Highest-severity technical findings

1. **`/search/image` and `/search/sketch` ignore the frontend's `top_k`, `page`, and `page_size`.** These are declared as FastAPI `Query` parameters in `backend/app/api/routes/search.py`, but the frontend sends them in the multipart form body (`frontend/src/api/client.ts::searchImage` / `searchSketch`). Result: image/sketch searches always use default `top_k=30`, `page=1`, `page_size=30`, and image/sketch pagination cannot work. Verified: form-only request returned 19 items with `page_size=30`; query-parameter request with `page_size=2` returned 2 items.
2. **Polyvore outfit graph contains 142,480 item IDs, but only 94,096 are indexed.** 48,384 graph items (34.0%) have no embedding or image metadata. In a 200-seed diagnostic sample, 333 of 1,000 recommendations (33.3%) referenced non-indexed items. Those recommendations will show "Image unavailable" and receive no visual score.
3. **Relevance floors plus attribute filtering can produce very short lists.** Live query `"red floral dress"` returned only 5 total results even though the catalogue is large, because the colour/pattern metadata filter over-narrows the candidate set. This may be defensible, but it needs to be explained as a design choice, not hidden.
4. **Two verification scripts are stale and report misleading status.** `scripts/verify_datasets.py` looks for `datasets/FashionIQ/images` instead of `datasets/FashionIQ/fashionIQ_dataset/images`, so it reports FashionIQ as "RAR downloaded (not extracted)" although 74,381 images are present. `scripts/validate.py` fails one assertion because it expects DeepFashion2 to return results for `"summer shoes"`, a category DeepFashion2 does not contain.
5. **`pydantic-settings` is missing from `requirements.txt`.** `backend/app/core/config.py` imports `pydantic_settings`, and the current venv has it, but a fresh `setup.sh` / `setup.bat` install would fail to import the backend. `setup.sh` also creates wrong dataset folders (`img_highres`, `annotations`, `datasets/FashionIQ/images`) that do not match the actual layouts.

### Suitability assessment

| Use | Verdict |
|---|---|
| College demo / project showcase | **Suitable**, if the demo uses verified queries and the limitations are stated honestly. |
| Viva / oral examination | **Suitable**, provided the student can explain that this is an engineering integration of CLIP + FAISS over three corpora, not a newly trained model. |
| Research paper / publication | **Not ready.** No quantitative evaluation, no ablation, no novelty claim, no comparison to published baselines on a benchmark protocol. |
| Production deployment | **Not ready.** No auth, no rate limiting, no CI, no containerisation, hard-coded local paths, and unresolved data-index consistency gaps. |

---

## 1. Project overview

### 1.1 What the project is

The project is a **cross-modal fashion search engine**. A user query can be:

- text (e.g. `"black leather bag"`),
- a photograph,
- a hand-drawn sketch,
- or text + image together.

The query is encoded into a 512-dimensional vector by **OpenCLIP ViT-B-32** (`laion2b_s34b_b79k`). Because text and images are mapped into the same embedding space and L2-normalised, a cosine-similarity nearest-neighbour search can compare any modality with every indexed product. The nearest products are retrieved from three **FAISS `IndexFlatIP`** indexes, merged, optionally filtered by category/attributes, floored by similarity, paginated, and shown in a React UI.

### 1.2 What is actually running

| Component | Status at audit time | Evidence |
|---|---|---|
| FastAPI backend | Running on `http://127.0.0.1:8001` | `/health` returned `"status":"ok"`, all three datasets loaded. |
| React/Vite frontend | Running on `http://127.0.0.1:5174` | `GET /` returned HTTP 200. |
| CLIP model | Loaded on NVIDIA RTX 3050 Ti Laptop GPU | `/health` reported GPU available, 4,095 MB total, 3,411 MB used. |
| FAISS indexes | Loaded | `/health` `faiss_index_type: "FlatIP"`, `/stats` totals 360,438. |
| Outfit graph | Loaded from Polyvore JSON | `/recommend` and `/outfit/compatibility` returned real scores. |
| Cache | Active | `/health` cache stats present; `/cache-stats` returned hits/misses. |

### 1.3 Repository shape (verified)

```
fashion-ai-project/
├── backend/app/                 FastAPI application
│   ├── api/routes/              health.py, datasets.py, search.py, recommend.py, upload.py, images.py
│   ├── core/                    config.py, exceptions.py, middleware.py, monitoring.py, logging_config.py
│   ├── schemas/                 requests.py, responses.py
│   ├── services/                search_service.py, recommendation_service.py, cache_service.py
│   └── utils/                   image_utils.py
├── src/                         model + retrieval library
│   ├── models/clip_wrapper.py
│   ├── embeddings/generator.py
│   ├── indexing/faiss_index.py
│   ├── retrieval/search.py
│   ├── retrieval/outfit_graph.py
│   ├── datasets/                deepfashion2.py, fashioniq.py, polyvore.py
│   └── config.py
├── frontend/src/                React 19 + TypeScript UI
├── frontend/e2e/ui.spec.ts      15 Playwright tests
├── configs/config.yaml          model/embedding/FAISS/search settings
├── scripts/                     preprocessing, embedding generation, index build, validation
├── embeddings/                  .npy embeddings + per-dataset FAISS indexes
├── datasets/                    DeepFashion2, FashionIQ, Polyvore
├── data/                        preprocessed metadata + uploads
└── requirements.txt, setup.sh, setup.bat
```

**Repository hygiene note:** there is a stray nested duplicate at `fashion-ai-project/fashion-ai-project/backend/...`. It is not imported by the running backend (which uses `backend/app`), but it is confusing and should be removed or explained. `notebooks/`, `outputs/`, `checkpoints/`, `models/`, and `vector_db/` are empty. No Git repository exists, so commit history, authorship, and development provenance cannot be verified.

---

## 2. Problem statement

### 2.1 Domain problem

Fashion catalogues are multi-modal and attribute-rich. A shopper may describe an item in words ("black leather shoulder bag"), show a photo of a similar item, or sketch a silhouette. Traditional keyword search fails when the query vocabulary does not match catalogue metadata, and single-modality image search fails when the user cannot supply a photo.

### 2.2 Technical problem

The project addresses this by learning/using a **shared vision-language embedding space**:

- map text, photos, and sketches to the same vector space,
- retrieve nearest catalogue items by cosine similarity,
- merge results from multiple heterogeneous fashion corpora,
- and expose the result through a usable web interface.

### 2.3 What the project actually solves

| Problem aspect | Implemented? | Evidence |
|---|---|---|
| Text-to-image retrieval | Yes | `CLIPModelWrapper.encode_text` + FAISS search. |
| Image-to-image retrieval | Yes | `encode_image` + FAISS search. |
| Sketch-to-image retrieval | Yes, via generic image encoder after sketch preprocessing | `image_utils.preprocess_sketch` + `search_sketch`. |
| Text+image fusion | Yes, simple weighted late fusion | `search_multimodal` normalises `text_emb * w + image_emb * (1-w)`. |
| Multi-corpus retrieval | Yes, index-level union + raw-score merge | `SemanticSearchEngine._search_all` + `_balance_datasets`. |
| Fashion-attribute understanding | Partial, heuristic metadata filtering | `_parse_text_query`, `_select_by_attributes`. |
| Outfit compatibility / recommendation | Yes, graph + visual hybrid | `OutfitGraph` + `RecommendationService`. |
| Personalisation | No | No user model; search history is display-only. |
| Autonomous agent behaviour | No | "Autonomous" appears only in the UI title; no planner/agent/LLM code exists. |

---

## 3. Objectives: stated vs implemented

The README states the objective as creating a cross-modal retrieval framework for text, sketches, and real-world images, with a vision-language model, a shared embedding space, real-time search, and "personalized-ish" discovery.

| Stated objective/component | Implementation evidence | Status |
|---|---|---|
| Vision-language retrieval model | `src/models/clip_wrapper.py` uses OpenCLIP `ViT-B-32` / `laion2b_s34b_b79k`. | **Implemented** (off-the-shelf, not trained) |
| Multimodal fashion embedding framework | One shared 512-D space; L2 normalisation in `encode_texts` / `encode_images`. | **Implemented** |
| Real-time semantic search | `/search/text`, `/search/image`, `/search/sketch`, `/search/multimodal`. Live text queries 44–101 ms; image 137 ms; sketch 84 ms. | **Implemented** |
| Text query understanding | Intent dictionary, attribute dictionary, query rewrites, category filter, attribute coverage tiers. | **Implemented, heuristic** |
| Cross-dataset ranking | `_search_all` unions per-index results; `_balance_datasets` sorts by raw cosine, weights only break ties. | **Implemented** |
| Personalised discovery | No user profile, no collaborative filtering, no personalisation signal. History is stored in `localStorage` and only displayed. | **Not implemented** |
| Outfit intelligence | `/recommend`, `/outfit/compatibility`, `/outfit/fill-in-the-blank`, `/outfit/similar`. | **Implemented (API)**; only `/recommend` is exposed in the UI |
| Research evaluation | No Recall@K / mAP / nDCG / human study. | **Not implemented** |
| Novel method | No new model, loss, or training procedure. | **Not implemented** |

---

## 4. Technology stack

| Layer | Technology | Evidence | Notes |
|---|---|---|---|
| Language | Python 3.12.3 | `venv/bin/python` reported 3.12.3 | `requirements.txt` says 3.10+, but the validated environment is 3.12. |
| Deep learning | PyTorch (`torch>=2.0.0`), torchvision | `requirements.txt`, `src/models/clip_wrapper.py` | CUDA 11.8 wheels are requested via `--extra-index-url`. |
| Vision-language model | OpenCLIP (`open_clip_torch`) `ViT-B-32`, pretrained `laion2b_s34b_b79k` | `configs/config.yaml`, `src/models/clip_wrapper.py` | 512-D embedding; fp16 on CUDA. |
| Vector search | FAISS (`faiss-cpu`) `IndexFlatIP` | `src/indexing/faiss_index.py`, `index_info.json` | Exact inner-product search; cosine because vectors are normalised. |
| Backend | FastAPI + Uvicorn, Pydantic v2, `pydantic-settings` | `backend/app/main.py`, `backend/app/core/config.py` | `pydantic-settings` is **not listed** in `requirements.txt` (gap). |
| Image handling | Pillow, NumPy | `backend/app/utils/image_utils.py` | Decode, verify, resize/preprocess, sketch normalisation. |
| Frontend | React 19, TypeScript ~6.0, Vite 8, Tailwind CSS 4, lucide-react | `frontend/package.json` | SPA with two tabs: Search and Statistics. |
| E2E testing | Playwright, Chromium | `frontend/playwright.config.ts`, `frontend/e2e/ui.spec.ts` | 15 tests, 1 worker, 120 s timeout. |
| Data | DeepFashion2, FashionIQ, Polyvore | `datasets/`, `data/`, `embeddings/` | 360,438 indexed items in total. |
| Monitoring | Custom timing middleware, GPU stats | `backend/app/core/monitoring.py` | Adds `X-Request-Time-Ms`; logs slow requests. |
| Caching | In-memory LRU + TTL | `backend/app/services/cache_service.py` | Used by text search only. |

---

## 5. System architecture

### 5.1 High-level architecture

```mermaid
flowchart TB
    User["User<br/>browser"] --> FE["React + Vite frontend<br/>HomePage / StatsPage<br/>port 5174"]
    FE -->|"JSON: /search/text, /similar, /recommend"| API["FastAPI backend<br/>port 8001"]
    FE -->|"multipart: /search/image, /search/sketch, /search/multimodal, /upload"| API
    FE -->|"image requests /images/..."| API

    API --> MW["Middleware<br/>CORS · upload limit · timing"]
    MW --> ROUTES["API routes<br/>search · recommend · datasets · health · upload · images"]

    ROUTES --> SS["SearchService<br/>query planning · filters · floors · pagination · cache"]
    ROUTES --> RS["RecommendationService<br/>outfit graph + visual hybrid"]
    ROUTES --> CACHE["ResponseCache<br/>LRU + TTL"]

    SS --> ENGINE["SemanticSearchEngine<br/>multi-index search + merge"]
    ENGINE --> CLIP["CLIPModelWrapper<br/>OpenCLIP ViT-B-32"]
    ENGINE --> FAISS["FAISS IndexFlatIP<br/>deepfashion2 · fashioniq · polyvore"]

    RS --> OG["OutfitGraph<br/>Polyvore outfits + compatibility"]
    RS --> PVEMB["Polyvore embeddings<br/>.npy"]

    FAISS --> STORE["embeddings/faiss<br/>embeddings/fashioniq/faiss<br/>embeddings/polyvore/faiss"]
    PVEMB --> STORE
    OG --> DATA["datasets/Polyvore/*.json"]
```

### 5.2 Component responsibilities

```mermaid
flowchart LR
    subgraph Frontend
        HP["HomePage"]
        SP["StatsPage"]
        SM["SearchModes"]
        SF["SearchForm"]
        IU["ImageUploader"]
        SC["SketchCanvas"]
        RL["ResultsList"]
        PC["ProductCard"]
        PP["ProductPreview"]
        US["useSearch hook"]
        CL["api/client.ts"]
    end

    subgraph Backend
        MAIN["app.main"]
        RT["api/routes/*"]
        SSVC["SearchService"]
        REC["RecommendationService"]
        CS["cache_service"]
        EX["exceptions"]
    end

    subgraph Library
        SSE["SemanticSearchEngine"]
        CW["CLIPModelWrapper"]
        FI["FAISSIndex"]
        OG["OutfitGraph"]
    end

    HP --> SM
    HP --> SF
    HP --> IU
    HP --> SC
    HP --> RL
    RL --> PC
    HP --> PP
    HP --> US
    US --> CL
    SP --> CL
    CL --> RT
    MAIN --> RT
    RT --> SSVC
    RT --> REC
    SSVC --> SSE
    SSVC --> CS
    SSE --> CW
    SSE --> FI
    REC --> OG
```

### 5.3 Offline indexing data flow

```mermaid
flowchart TD
    A["Raw datasets<br/>DeepFashion2 / FashionIQ / Polyvore"] --> B["Preprocessing scripts<br/>scripts/preprocess_*.py"]
    B --> C["Metadata JSON<br/>data/deepfashion2_metadata.json<br/>data/fashioniq_metadata.json<br/>datasets/Polyvore/polyvore_marqo_metadata.json"]
    C --> D["Embedding scripts<br/>scripts/run_embeddings.py<br/>scripts/generate_fashioniq_embeddings.py<br/>scripts/run_polyvore_embeddings.py"]
    D --> E["CLIP image encoder<br/>full image → 512-D L2-normalised"]
    E --> F[".npy matrices<br/>image_embeddings.npy per dataset"]
    F --> G["FAISS build<br/>IndexFlatIP + item_ids.pkl + metadata.pkl"]
    G --> H["Index directories<br/>embeddings/faiss<br/>embeddings/fashioniq/faiss<br/>embeddings/polyvore/faiss"]
```

### 5.4 Online query sequence (text search)

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant FE as React frontend
    participant API as FastAPI /search/text
    participant SS as SearchService
    participant SE as SemanticSearchEngine
    participant CLIP as CLIPModelWrapper
    participant FA as FAISS indexes
    participant C as ResponseCache

    U->>FE: Enter "black leather bag"
    FE->>API: POST {text, top_k, datasets, page, page_size}
    API->>SS: search_text(...)
    SS->>SS: _parse_text_query()<br/>intent=bag, attributes=colour+material
    SS->>C: cache.get(key)
    alt cache hit
        C-->>SS: cached items + total
    else cache miss
        SS->>SE: search_by_text(clip_text, deep pool)
        SE->>CLIP: encode_text(text)
        CLIP-->>SE: 512-D L2-normalised vector
        SE->>FA: search each selected index
        FA-->>SE: per-dataset (ids, cosine scores, metadata)
        SE->>SE: _search_all(): union + sort by score
        SE-->>SS: SearchResult
        SS->>SS: category filter → attribute coverage filter
        SS->>SS: _balance_datasets() → _apply_min_score()
        SS->>C: cache.set(key, filtered items)
    end
    SS->>SS: _build_pagination()
    SS->>SS: _add_image_urls()
    SS-->>API: {items, pagination, query_time_ms, query_type, total_results, score_meaning}
    API-->>FE: JSON
    FE-->>U: Result cards + scores + pagination
```

### 5.5 Runtime topology

```mermaid
flowchart LR
    Browser["Browser<br/>http://127.0.0.1:5174"] --> Vite["Vite dev server :5174<br/>proxy /api → :8001<br/>proxy /images → :8001"]
    Vite --> FastAPI["FastAPI :8001"]
    FastAPI --> GPU["NVIDIA RTX 3050 Ti<br/>CUDA"]
    FastAPI --> RAM["RAM<br/>FAISS indexes + CLIP model"]
    FastAPI --> Disk["Disk<br/>datasets/ · embeddings/ · data/"]
```

---

## 6. Feature audit

Status legend: **Implemented** = code exists and was exercised successfully; **Partial** = works with a meaningful limitation; **API-only** = backend exists but no UI; **Not implemented** = no code; **Broken** = code exists but does not behave as the client expects.

| # | Feature | Status | Evidence / notes |
|---|---|---|---|
| 1 | Text → image search | **Implemented** | `POST /search/text`; live queries returned results with cosine scores. |
| 2 | Image → image search | **Implemented** | `POST /search/image`; live test returned 19 items, 137 ms, top score 0.917. |
| 3 | Sketch → image search | **Implemented** | `POST /search/sketch`; synthetic dress sketch returned 30 items, 84 ms, top score 0.789. A photo upload is correctly rejected as `EmptySketch`. |
| 4 | Multimodal text+image | **Implemented** | `POST /search/multimodal`; live test returned 5 items above floor. |
| 5 | Multi-dataset merge | **Implemented** | `SemanticSearchEngine._search_all`; `_balance_datasets` sorts by raw cosine. |
| 6 | Dataset filtering | **Partial** | Only text search accepts `datasets`. Image/sketch routes do not accept a dataset filter; multimodal accepts `datasets` as a form field, but the frontend does not send it. No dataset selector is rendered in the UI. |
| 7 | Category filtering (user-facing) | **Not implemented** | `frontend/src/utils/categories.ts` defines `getCategoryList` and `filterByCategories`, but no component imports them. README claim of a category filter is stale. |
| 8 | Query-intent category filtering | **Implemented (server-side heuristic)** | `_detect_text_intent`, `_matches_category`; e.g. `"bag"` filters to bag-like metadata. |
| 9 | Colour/material/pattern/style filtering | **Implemented (heuristic)** | `_parse_attributes`, `_attribute_coverage`, `_select_by_attributes`; only uses metadata text, not visual attributes. |
| 10 | Relevance floors | **Implemented** | `min_similarity_text=0.30`, intent `0.28`, attribute-verified `0.24`, image `0.70`, sketch `0.55`, multimodal `0.50`. |
| 11 | Pagination | **Partial** | Text search works. Image/sketch `top_k/page/page_size` are declared as `Query` parameters but the frontend sends them as form fields, so they are ignored. Similar/recommend paginate in the service. |
| 12 | Search history | **Implemented** | `useSearch` stores last 10 queries in `localStorage`; display-only, does not affect ranking. |
| 13 | Product preview modal | **Implemented** | `ProductPreview.tsx`; opens from card click, closes with Escape/backdrop/back button, restores scroll. |
| 14 | Deep links (`?similar=`, `?recommend=`) | **Implemented** | `HomePage.tsx` parses URL params and calls `/similar` or `/recommend`. |
| 15 | Similar items | **Implemented** | `POST /similar`; excludes the seed item. |
| 16 | Outfit recommendations | **Implemented** | `POST /recommend`; UI "Outfit" button on Polyvore cards. |
| 17 | Outfit compatibility | **API-only** | `POST /outfit/compatibility`; live call returned `compatibility_score=0.7692`. |
| 18 | Fill-in-the-blank | **API-only** | `POST /outfit/fill-in-the-blank`; implemented in service. |
| 19 | Similar outfits | **API-only** | `POST /outfit/similar`; implemented in service. |
| 20 | Dataset statistics dashboard | **Implemented** | `StatsPage.tsx` uses `/stats`, `/health`, `/datasets`, `/cache-stats`. |
| 21 | Health endpoint | **Implemented** | `/health` returns model, GPU, datasets, cache, index stats. |
| 22 | Image serving | **Implemented** | `/images/{dataset}/{item_id}`; live request returned `200 image/jpeg`. |
| 23 | Upload endpoint | **Implemented but unused by UI** | `/upload` validates and saves; the UI sends files directly to search endpoints instead. |
| 24 | Upload size limit | **Implemented** | `UploadSizeLimitMiddleware` checks `Content-Length` before buffering; 10 MB default. |
| 25 | Image validation / corruption handling | **Implemented** | `decode_image` verifies and fully decodes; Playwright covers bad uploads. |
| 26 | Path-traversal protection | **Implemented** | `images.py` rejects `..`, leading `/`, backslashes; verifies resolved path under dataset root. |
| 27 | Standardised error bodies | **Implemented** | `{success:false, error:{code,message,details}}` via `backend/app/core/exceptions.py`. |
| 28 | CORS | **Implemented** | Allows localhost/127.0.0.1 ports 5173/5174 plus a placeholder production origin. |
| 29 | Response cache | **Partial** | LRU+TTL exists, but only `search_text` uses it. Image/sketch/multimodal/similar/recommend are not cached. |
| 30 | Request timing | **Partial** | Middleware adds `X-Request-Time-Ms`, but `query_time_ms` is hard-coded `0.0` for multimodal, similar, recommend, and outfit endpoints. |
| 31 | Structured logging | **Implemented** | `JSONFormatter` and `logging_config.py`; optional JSON log format. |
| 32 | GPU monitoring | **Implemented** | `/health` reports GPU name, total/used memory. |
| 33 | Authentication / authorisation | **Not implemented** | No users, tokens, or protected endpoints. |
| 34 | Rate limiting | **Not implemented** | No limiter middleware. |
| 35 | Personalisation | **Not implemented** | No user profiles or behavioural signals. |
| 36 | FashionIQ caption retrieval | **Not implemented** | Captions exist in metadata (21,063 images) but are not used for ranking. |
| 37 | Fine-tuning / training | **Not implemented** | No training script, loss, optimizer, or fine-tuned checkpoint. |
| 38 | Region-level fashion embeddings | **Not implemented** | DeepFashion2 bounding boxes/landmarks are stored, but embeddings are whole-image; no crops. |
| 39 | Sketch-specific model | **Not implemented** | Sketch is passed through the same CLIP image encoder after preprocessing. |
| 40 | Quantitative retrieval evaluation | **Not implemented** | No Recall@K, mAP, nDCG, MRR, or labelled evaluation set. |
| 41 | Backend unit/integration tests | **Not implemented** | No `test_*.py`, `conftest.py`, or pytest configuration. |
| 42 | CI/CD | **Not implemented** | No `.github/`, no CI YAML. |
| 43 | Containerisation | **Not implemented** | No Dockerfile or compose file. |
| 44 | Reproducible Python install | **Broken** | `pydantic-settings` missing from `requirements.txt`; setup scripts create wrong dataset paths. |
| 45 | Object storage mode | **Not implemented** | `image_storage_mode` config exists, but object mode only raises "disabled"; no storage integration. |
| 46 | Evaluation/benchmark harness | **Not implemented** | `benchmark_report.json` is a small timing report, not a retrieval-quality benchmark. |

---

## 7. AI/ML methodology

### 7.1 Representation model

- Model: OpenCLIP `ViT-B-32`.
- Pretrained weights: `laion2b_s34b_b79k`.
- Embedding dimension: 512.
- Text encoder and image encoder share the same latent space.
- Both text and image embeddings are L2-normalised:
  - `src/models/clip_wrapper.py::encode_images`: `emb = emb / emb.norm(dim=-1, keepdim=True)`.
  - `src/models/clip_wrapper.py::encode_texts`: same normalisation.
- Because vectors are unit length, inner product equals cosine similarity.
- FAISS uses `IndexFlatIP`, so search is exact (no approximate recall loss).
- On CUDA, the model runs in fp16.

### 7.2 Text query planning

`backend/app/services/search_service.py` implements a deterministic, rule-based query planner:

1. **Intent detection** (`_detect_text_intent`): matches word-bounded terms from `_TEXT_INTENTS` (t-shirt, sweater, shirt, bag, dress, etc.). The longest matching term wins; priority order breaks ties.
2. **Attribute extraction** (`_parse_attributes`): matches colour, material, pattern, style, and brand terms from `_ATTRIBUTE_TERMS`.
3. **Query rewriting** (`_rewrite_query_for_clip`): maps terms CLIP handles poorly, e.g. `chappals → sandal`, `jumpers → sweater`, `frocks → dress`.
4. **Category filtering** (`_matches_category`): keeps only items whose metadata category/category_group/text contains a category term.
5. **Attribute filtering** (`_select_by_attributes`): computes attribute coverage for each candidate, then selects the highest coverage tier with at least 3 items. If fewer than 3 attribute matches exist, it does **not** over-filter; it keeps the category matches.
6. **Deep candidate pool**: typed queries retrieve `min(max(top_k * 60, 2000), 3000)` candidates before filtering, so the final `top_k` is not starved by the filter.
7. **Relevance floor**: selected based on query type:
   - general text: 0.30,
   - intent-only: 0.28,
   - intent + attributes: 0.24.

This is a **heuristic metadata planner**, not a learned query-understanding model. It has no semantic parser and no learned relevance model.

### 7.3 Multimodal fusion

`SearchService.search_multimodal`:

```python
text_emb = model.encode_text(text)
image_emb = model.encode_image(image)
fused = text_emb * text_weight + image_emb * (1 - text_weight)
fused = fused / np.linalg.norm(fused)
```

Default `text_weight = 0.5`. This is **late fusion by linear combination** in a shared space. It is simple and valid, but it is not trained or calibrated; the optimal weight is not learned.

### 7.4 Sketch handling

`backend/app/utils/image_utils.py::preprocess_sketch`:

1. Convert to grayscale.
2. Detect stroke polarity (dark-on-light or light-on-dark).
3. Binarise strokes.
4. Reject blank or solid-fill images (`EmptySketch`, `NotASketch`).
5. Crop to the stroke bounding box.
6. Resize preserving aspect ratio.
7. Centre on a 512×512 white canvas.
8. Convert back to RGB and pass through the **same CLIP image encoder**.

There is no sketch-specific encoder and no sketch-photo paired training. The method assumes CLIP's image encoder transfers to line art after normalisation.

### 7.5 Ranking, merging, and scoring

- `SemanticSearchEngine._search_all` queries each selected index, concatenates results, and sorts by raw cosine descending.
- `_balance_datasets` also sorts by raw cosine; dataset weights are only tie-breakers. `max_results_per_dataset` defaults to 0 (no cap).
- `_apply_min_score` drops items below the mode's absolute floor.
- Displayed `score` is the **raw FAISS cosine similarity**, not a probability or accuracy.
- The frontend's "Relative match" is `score / top_score`, explicitly labelled as relative and not accuracy (`ProductCard.tsx`, `ProductPreview.tsx`).
- `total_results` is the count **after** filtering, balancing, and flooring, not the size of the catalogue.

### 7.6 Recommendation / outfit methodology

`src/retrieval/outfit_graph.py` and `backend/app/services/recommendation_service.py`:

- **Outfit graph**: loads `train_no_dup.json`, `valid_no_dup.json`, `test_no_dup.json`, and `fashion_compatibility_prediction.txt` from `datasets/Polyvore`.
- **Recommendation**: same-outfit peers get score 1.0; cross-category peers get 1.5; items from outfits with ≥2 shared categories get overlap × 0.3. Hybrid score = `0.4 × graph_score + 0.6 × CLIP visual similarity`.
- **Compatibility**: `0.5 × graph co-occurrence ratio + 0.5 × mean pairwise CLIP similarity`.
- **Fill-in-the-blank**: mean embedding of question items, cosine-ranked against answer items.
- **Similar outfits**: `0.3 × category Jaccard + 0.7 × mean-embedding visual similarity`.

This is a **graph + heuristic hybrid**, not a learned compatibility model. It is a reasonable engineering feature, but it should not be presented as a research contribution unless evaluated.

### 7.7 What is missing from the ML methodology

| Missing element | Consequence |
|---|---|
| Training/fine-tuning on fashion data | Domain gap between LAION-pretrained CLIP and fashion catalogue images. |
| Learned query parser | Attributes are keyword lists; synonyms outside the lists are missed. |
| Learned fusion weights | `text_weight=0.5` is a default, not optimised. |
| Region-level embeddings | Whole images are embedded; background and multiple garments can dominate. |
| Hard-negative mining / metric learning | No retrieval-specific embedding adaptation. |
| Evaluation protocol | No way to prove the system is better than a CLIP baseline. |
| Ablation | No evidence that metadata filters/floors improve results rather than just change them. |

---

## 8. Datasets, embeddings, and indexes

### 8.1 Dataset inventory (verified on disk and through the API)

| Dataset | Image files on disk | Indexed vectors | Embedding file (size) | Index directory (size) | Metadata fields |
|---|---:|---:|---|---|---|
| DeepFashion2 | 191,961 | 191,961 | `embeddings/image_embeddings.npy` (375 MB) | `embeddings/faiss/` (388 MB) | `category`, `category_id`, `category_group`, `bounding_box`, `landmarks`, `pair_id`, `source`, `image_path` |
| FashionIQ | 74,381 | 74,381 | `embeddings/fashioniq/image_embeddings.npy` (146 MB) | `embeddings/fashioniq/faiss/` (152 MB) | `image_id`, `categories`, `splits`, `captions`, `num_captions`, `triplets` |
| Polyvore | 94,096 | 94,096 | `embeddings/polyvore/image_embeddings.npy` (184 MB) | `embeddings/polyvore/faiss/` (191 MB) | `item_id`, `image_path`, `category`, `text` |
| **Total** | **360,438** | **360,438** | — | — | — |

`/embedding-status` confirmed shapes:

```text
deepfashion2  [191961, 512]
fashioniq     [74381, 512]
polyvore      [94096, 512]
```

### 8.2 Dataset-specific realities

**DeepFashion2**

- 191,961 JPEG images and 191,961 annotation JSONs.
- Metadata is category-only for retrieval purposes; it has bounding boxes and landmarks but **no colour, material, or pattern fields**.
- Because the attribute filter relies on metadata text, DeepFashion2 cannot satisfy colour/material queries. This is why queries like `"black leather bag"` are served mainly by Polyvore/FashionIQ.
- 13 category IDs are defined in `configs/config.yaml`; preprocessing output includes category and category group.
- Embeddings are whole-image, not garment crops, despite bounding boxes being available.

**FashionIQ**

- 74,381 PNG images.
- 74,381 metadata records, but only **21,063 have captions** (≈28.3%).
- Captions and triplets are stored, but **not used for retrieval**.
- The dataset is indexed as images only; the relative-caption benchmark is not implemented.
- The project's `verify_datasets.py` mistakenly checks `datasets/FashionIQ/images` and reports the dataset as not extracted. The actual path is `datasets/FashionIQ/fashionIQ_dataset/images`.

**Polyvore**

- 94,096 images and items in `polyvore_marqo_metadata.json`.
- Each item has `item_id`, `image_path`, `category`, `text`.
- Outfit graph loads 21,889 outfits, 142,480 graph item IDs, and 7,076 compatibility rows.
- **Data-index mismatch:** only 94,096 graph item IDs are present in the metadata/index; **48,384 graph items (34.0%) are not indexed**. The outfit graph therefore references many items that cannot be displayed as images or scored visually. In a diagnostic sample of 200 seed items, 333 of 1,000 recommendations (33.3%) were non-indexed.

### 8.3 Index configuration

From each `index_info.json`:

| Dataset | `index_type` | `n_vectors` | `n_items` | `embedding_dim` |
|---|---|---:|---:|---:|
| DeepFashion2 | `Flat` | 191,961 | 191,961 | 512 |
| FashionIQ | `Flat` | 74,381 | 74,381 | 512 |
| Polyvore | `flat` | 94,096 | 94,096 | 512 |

`src/indexing/faiss_index.py`:

- `build()` calls `faiss.normalize_L2(embeddings)` before adding.
- Flat path: `faiss.IndexFlatIP(embedding_dim)`.
- IVF path exists (`IndexIVFFlat`) but the shipped indexes are Flat.
- `search()` normalises the query and returns `(item_ids, scores, metadata)`.
- Persistence: `index.faiss`, `item_ids.pkl`, `metadata.pkl`, `index_info.json`.

---

## 9. Implementation progress

This table is an **auditor's assessment**, not a measured completion percentage. The evidence column is the basis for each status.

| Workstream | Status | Evidence | Remaining work |
|---|---|---|---|
| Dataset acquisition and extraction | **Mostly complete** | 191,961 + 74,381 + 94,096 images present; metadata generated. | Fix Polyvore graph/index item mismatch; reconcile verification script paths. |
| Preprocessing | **Complete for the indexed corpora** | Metadata files exist with expected record counts. | Document extraction steps; remove stale preprocess paths. |
| Embedding generation | **Complete** | `.npy` shapes match index counts. | Re-run only if model/preprocessing changes; document exact commands. |
| FAISS indexing | **Complete** | Three indexes load and serve queries. | Add checksum/integrity checks; optionally HNSW/IVF for scale. |
| Text retrieval | **Complete** | Live queries; intent/attribute planner; floors. | Fix over-filtering; add quantitative evaluation. |
| Image retrieval | **Complete** | Live image search. | Fix Query/Form parameter bug; add image pagination. |
| Sketch retrieval | **Complete (heuristic)** | Live synthetic sketch search; Playwright test. | Add sketch-specific evaluation; improve preprocessing robustness. |
| Multimodal retrieval | **Complete (fixed-weight fusion)** | Live multimodal search. | Learn/calibrate weight; report timing. |
| Multi-dataset ranking | **Complete (raw cosine)** | `_balance_datasets`; live mixed results. | Evaluate cross-dataset calibration; dataset weights are currently tie-breakers only. |
| Outfit recommendation | **Complete (graph + visual)** | Live `/recommend`. | Fix graph/index mismatch; evaluate recommendation quality. |
| Outfit compatibility / FITB / similar outfits | **Complete API** | Code and live compatibility call. | Add UI; add evaluation. |
| Frontend search UX | **Complete** | Four modes, cards, preview, history, deep links, stats. | Add dataset/category filters; fix image/sketch pagination. |
| API hardening | **Mostly complete** | Errors, CORS, upload limit, path checks, cache, timing. | Add auth/rate limiting; remove placeholder CORS origin. |
| Testing | **Partial** | 15 Playwright tests; `validate.py` 42/43. | Fix stale validation; add backend tests; add CI. |
| Evaluation / research validation | **Not started** | No metrics or labelled evaluation. | Build a retrieval evaluation protocol. |
| Documentation | **Partial** | README is detailed but stale in several places. | Reconcile claims; add reproducibility and evaluation sections. |
| Deployment | **Not started** | No Docker/CI; dev servers only. | Containerise; add environment config and secrets. |

---

## 10. Testing and verification

### 10.1 Playwright E2E suite

`frontend/e2e/ui.spec.ts` contains **15 tests**:

1. Home page: search UI loads, header shows indexed stats.
2. Home page: search mode tabs switch inputs in place.
3. Text search: loading state, real API round-trip, result grid with images + scores.
4. Text search: empty query shows validation hint.
5. Image search: upload target-project image, preview, real image→image retrieval.
6. Image search: no image selected shows hint.
7. Sketch search: draw on canvas, real sketch→image retrieval.
8. Multimodal search: text + image → real retrieval.
9. Results: no phantom pagination on bounded results.
10. Error state: backend rejection of a bad upload surfaces visibly.
11. Deep link (similar): card action opens similar-items retrieval.
12. Preview: card opens details; back arrow closes without re-searching.
13. Preview: Escape and browser back close it without losing results.
14. Preview: card actions still open deep links instead of the preview.
15. Preview: closing restores scroll position and result order.

**Last verified result during this engagement:** **15/15 passing** (prior to the final audit pass). The suite targets `http://127.0.0.1:5174`, 1 worker, Chromium. It was **not re-run in the final read-only pass** to avoid writing Playwright artefacts into the project.

### 10.2 Backend validation script

`scripts/validate.py` was run live:

```text
RESULTS: 42 passed, 1 failed out of 43 tests
WARNING: 1 tests failed
```

The single failure:

```text
FAIL  df2 search returns items
```

Cause: the script queries `"summer shoes"` against `deepfashion2`, expecting `total_results > 0`. DeepFashion2 contains clothing only (tops, dresses, bottoms, outerwear); shoes do not exist in that corpus. The current relevance floors and intent filters correctly return no items. **This is a stale test assertion, not a retrieval regression.** The test should be changed to a clothing query, e.g. `"short sleeve top"` (verified to return items).

### 10.3 Dataset verification script

`scripts/verify_datasets.py --verbose` reported:

- DeepFashion2: 191,961 images, preprocessed YES.
- FashionIQ: **0 images, "RAR DOWNLOADED (not extracted)"** — **incorrect**, because 74,381 images exist at `datasets/FashionIQ/fashionIQ_dataset/images`.
- Polyvore: 94,096 images, **"Preprocessed: NO"** — **misleading**, because `datasets/Polyvore/polyvore_marqo_metadata.json` exists and is used by the index.
- Total images found: 286,057 (undercounts the true 360,438 because FashionIQ is not counted).

This script needs path fixes before it is shown in a viva.

### 10.4 Live runtime checks performed

| Check | Result |
|---|---|
| `GET /health` | `status=ok`, GPU available, 3 datasets, cache stats present. |
| `GET /stats` | `total_items=360438`, `total_datasets=3`. |
| `GET /datasets` | Three datasets with correct item counts. |
| `GET /embedding-status` | Shapes `[191961,512]`, `[74381,512]`, `[94096,512]`. |
| `GET /openapi.json` | 17 documented paths (search, recommend, outfit, images, upload, status). |
| `POST /search/text` × 5 queries | All 200; 44–101 ms; real items. |
| `POST /search/image` | 200; 19 items; 137 ms; top score 0.917. |
| `POST /search/sketch` (photo) | 422 `EmptySketch` — correct validation. |
| `POST /search/sketch` (synthetic dress) | 200; 30 items; 84 ms; top score 0.789. |
| `POST /search/multimodal` | 200; 5 items; `query_time_ms=0.0`. |
| `POST /similar` | 200; 5 items; `query_time_ms=0.0`; excludes seed. |
| `POST /recommend` | 200; 10 items; scores/hybrid scores present; `query_time_ms=0.0`. |
| `POST /outfit/compatibility` | 200; `compatibility_score=0.7692`; graph 1.0, visual 0.5385. |
| `GET /images/polyvore/100002074_1` | 200 `image/jpeg`. |
| `GET /api/images/polyvore/100002074_1` | 404 — `/api` is a Vite proxy prefix, not a backend route. |
| Frontend `GET /` | 200. |

### 10.5 Test coverage gaps

- No pytest unit tests for `SearchService`, `outfit_graph`, `image_utils`, or `faiss_index`.
- No test for the image/sketch Query-vs-Form bug.
- No test for the Polyvore graph/index mismatch.
- No test for `/outfit/fill-in-the-blank` or `/outfit/similar`.
- No test for cache eviction/TTL.
- No test for CORS behavior.
- No test for concurrent requests or GPU memory pressure.
- No retrieval-quality test (by definition, since no evaluation exists).

---

## 11. Literature survey

This section separates **verified references** (checked during this audit via publisher/arXiv pages or canonical knowledge) from **details that should be re-verified** before submission. Do not present unverified citation details as certain.

### 11.1 Core foundation models and retrieval

| # | Work | Reference | Relevance to this project | Verification |
|---|---|---|---|---|
| 1 | **CLIP** — *Learning Transferable Visual Models From Natural Language Supervision* | Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever. ICML 2021, PMLR 139:8748–8763. arXiv:2103.00020. | The shared text/image embedding idea underlying every search mode. | Canonical reference; bibliographic details should be re-checked against the ICML page before final submission. |
| 2 | **OpenCLIP** | Gabriel Ilharco, Mitchell Wortsman, Ross Wightman, Cade Gordon, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, Hongseok Namkoong, John Miller, Hannaneh Hajishirzi, Ali Farhadi, Ludwig Schmidt. *OpenCLIP*. Zenodo, 2021. DOI:10.5281/zenodo.5143773. | The exact implementation and pretrained weights used (`ViT-B-32`, `laion2b_s34b_b79k`). | Widely used; confirm the Zenodo version/DOI you cite. |
| 3 | **FAISS** — *Billion-scale similarity search with GPUs* | Jeff Johnson, Matthijs Douze, Hervé Jégou. IEEE Transactions on Big Data, 7(3):535–547, 2021. arXiv:1702.08734. | Exact/approximate nearest-neighbour search; this project uses `IndexFlatIP`. | Canonical reference; confirm volume/pages if required by your citation style. |
| 4 | **FashionCLIP** — *Contrastive language and vision learning of general fashion concepts* | Patrick John Chia, Giuseppe Attanasio, Federico Bianchi, Silvia Terragni, Ana Rita Magalhães, Diogo Goncalves, Ciro Greco, Jacopo Tagliabue. Scientific Reports 12, 18958 (2022). arXiv:2204.03972. | The most direct fashion-domain alternative to off-the-shelf CLIP; a natural baseline/future work. | **Verified** via arXiv/publisher search during this audit. |
| 5 | **FashionIQ** — *Fashion IQ: A New Dataset Towards Retrieving Images by Natural Language Feedback* | Hui Wu, Yupeng Gao, Xiaoxiao Guo, Ziad Al-Halah, Steven Rennie, Kristen Grauman, Rogerio Feris. CVPR 2021, pp. 11307–11317. | The project indexes FashionIQ images but does **not** implement relative-caption composed retrieval. | **Verified** via CVF Open Access during this audit. |
| 6 | **DeepFashion2** — *DeepFashion2: A Versatile Benchmark for Detection, Pose Estimation, Segmentation and Re-Identification of Clothing Images* | Yuying Ge, Ruimao Zhang, Xiaogang Wang, Xiaoou Tang, Ping Luo. CVPR 2019, pp. 5337–5345. | The project uses DeepFashion2 images and category metadata, but not its detection/segmentation/re-id tasks. | **Verified** via CVF Open Access during this audit. |
| 7 | **Polyvore outfits / fashion compatibility** — *Learning Type-Aware Embeddings for Fashion Compatibility* | Mariya I. Vasileva, Bryan A. Plummer, Krishna Dusad, Shreya Rajpal, Ranjitha Kumar, David Forsyth. ECCV 2018. arXiv:1803.09196. | The conceptual basis for outfit compatibility; this project uses a graph/co-occurrence heuristic instead of the learned type-aware embedding. | **Needs verification:** confirm that the exact `xthan/Polyvore` files used here originate from this benchmark; the local dataset's provenance is not documented in the repo. |
| 8 | **Composed image retrieval (CLIP4Cir)** — *Effective Conditioned and Composed Image Retrieval Combining CLIP-Based Features* | Alberto Baldrati, Marco Bertini, Tiberio Uricchio, Alberto Del Bimbo. CVPR 2022. arXiv:2203.15256 (citation details to verify). | The natural extension of this project's multimodal fusion; the project does not implement reference-image + modification-text retrieval. | **Citation details need verification** before use. |
| 9 | **Pic2Word** — *Pic2Word: Mapping Pictures to Words for Zero-shot Composed Image Retrieval* | Kuniaki Saito, Kihyuk Sohn, Xiang Zhang, Chun-Liang Li, Chen-Yu Lee, Kate Saenko, Tomas Pfister. CVPR 2023. arXiv:2302.03084 (citation details to verify). | A stronger zero-shot composed-retrieval approach; useful as future work/comparison. | **Citation details need verification.** |
| 10 | **CLIPScore** — *CLIPScore: A Reference-free Evaluation Metric for Image Captioning* | Jack Hessel, Ari Holtzman, Maxwell Forbes, Ronan Le Bras, Yejin Choi. EMNLP 2021. arXiv:2104.08718. | Could be used to evaluate caption-image alignment if FashionIQ captions are used. | Known reference; confirm details if cited. |

### 11.2 How the project relates to the literature

- **It uses CLIP/OpenCLIP as a frozen feature extractor.** This is standard zero-shot retrieval, not a new representation-learning method.
- **It uses FAISS exact search.** This is standard vector retrieval, not a new index or ANN algorithm.
- **It indexes three corpora.** This is engineering integration, not a new dataset contribution.
- **It adds heuristic query planning and outfit graph features.** These are useful system contributions, but they are not evaluated against baselines.
- **It does not address the FashionIQ composed-retrieval task** even though it uses FashionIQ images.
- **It does not train a fashion-specific model** like FashionCLIP.
- **It does not learn outfit compatibility** like type-aware embedding methods.

### 11.3 Suggested literature-survey narrative

1. Start with CLIP and the shared embedding space.
2. Explain why fashion is a hard domain (fine-grained attributes, vocabulary gap, multi-modal queries).
3. Introduce FashionCLIP as the domain-adapted alternative.
4. Introduce FashionIQ as the composed-retrieval benchmark.
5. Introduce DeepFashion2 as the detection/segmentation benchmark.
6. Introduce Polyvore/outfit compatibility as the recommendation side.
7. Introduce FAISS as the scalable retrieval backend.
8. Position this project as an **integration prototype** that combines these ideas, not as a new model.
9. State the missing evaluation and propose it as future work.

---

## 12. Comparison with existing work

| System / approach | What it does | This project | Honest comparison |
|---|---|---|---|
| **CLIP zero-shot retrieval** | Text/image nearest neighbours in a shared space. | Uses the same idea. | The project is a CLIP retrieval application, not a new method. |
| **FashionCLIP** | Fashion-domain contrastive model trained on fashion data. | Uses generic OpenCLIP, no fashion fine-tuning. | FashionCLIP is likely stronger on fashion attributes; the project does not compare against it. |
| **FashionIQ composed retrieval** | Retrieve a target image from a reference image + relative caption. | Indexes FashionIQ images, but does not implement relative-caption retrieval. | Major missing capability relative to the benchmark. |
| **DeepFashion2 benchmarks** | Detection, pose, segmentation, re-identification with rich annotations. | Uses images + category metadata only. | The project ignores most DeepFashion2 annotations. |
| **Polyvore outfit compatibility models** | Learn type-aware embeddings for outfit compatibility. | Graph co-occurrence + CLIP visual similarity. | The project's compatibility is heuristic, not learned or benchmarked. |
| **FAISS-based visual search** | Scalable nearest-neighbour search. | Uses `IndexFlatIP`. | Standard and correct for 360k items; not novel. |
| **Commercial fashion search** | Attribute extraction, ranking, personalisation, A/B testing. | No personalisation, no ranking model, no A/B evaluation. | Prototype-level, not production-level. |

### 12.1 What would make the comparison credible

- Implement a **CLIP-only baseline** and a **metadata-filtered variant**, then report Recall@K / mAP on a labelled query set.
- Compare **OpenCLIP vs FashionCLIP** on the same queries.
- Implement **FashionIQ relative-caption retrieval** and compare with CLIP4Cir/Pic2Word-style baselines.
- Evaluate **outfit compatibility** against the Polyvore compatibility labels.
- Report **latency vs recall** for Flat vs IVF/HNSW.

---

## 13. Limitations and risk register

### 13.1 Scientific limitations

| Limitation | Impact | Severity |
|---|---|---|
| No training or fine-tuning | Generic CLIP may miss fine-grained fashion attributes. | High for research claims |
| No quantitative evaluation | Cannot claim retrieval quality or compare to baselines. | High |
| No ablation | Cannot attribute gains to filters, floors, or fusion. | High |
| No labelled relevance set | No ground truth for Recall@K/mAP. | High |
| Full-image embeddings | Background and multiple garments can dominate; DeepFashion2 bounding boxes are unused. | Medium–High |
| Heuristic attribute parsing | Vocabulary outside the hard-coded lists is missed. | Medium |
| Fixed multimodal weight | `text_weight=0.5` is not tuned. | Medium |
| No sketch-specific training | Sketch retrieval relies on CLIP's generic image encoder. | Medium |
| No personalisation | "Personalized-ish" is not implemented. | Low–Medium |
| "Autonomous" is only a title | No agent/planner/LLM code exists. | Medium for framing |

### 13.2 Engineering limitations and defects

| Issue | Evidence | Impact | Recommended fix |
|---|---|---|---|
| Image/sketch `top_k`, `page`, `page_size` ignored | `search.py` declares them as `Query`; `client.ts` sends them in FormData. Form-only request used `page_size=30`; query-param request used `page_size=2`. | Image/sketch pagination is broken; result count is fixed at defaults. | Declare them as `Form` for multipart endpoints, or send them as query params from the frontend. |
| Polyvore graph/index mismatch | 142,480 graph items vs 94,096 indexed; 48,384 missing (34.0%). Sample: 333/1,000 recommendations missing. | Recommendations can show 404 images and lose visual scores. | Filter graph recommendations to indexed IDs, or index the missing items. |
| Attribute filter over-narrows | `"red floral dress"` returned only 5 results. | Users may see very short lists for attribute-rich queries. | Raise the candidate pool, relax attribute tiers, or show a "filtered by metadata" notice. |
| `query_time_ms=0.0` for some modes | Hard-coded in `search_multimodal`, `similar_items`, and `/recommend`. | Misleading performance display. | Measure around the full operation. |
| Cache only used for text | `search_text` uses `cache`; other modes do not. | Repeated image/sketch queries re-run inference. | Add cache keys for all modes if safe. |
| `pydantic-settings` missing from requirements | Backend imports it; venv has it; `requirements.txt` does not list it. | Fresh setup fails to start backend. | Add `pydantic-settings` to requirements. |
| Setup scripts create wrong dataset paths | `setup.sh` creates `datasets/DeepFashion2/img_highres`, `annotations`, `datasets/FashionIQ/images`; actual paths differ. | New users cannot reproduce the data layout. | Align scripts with `configs/config.yaml` and actual directories. |
| Verification script stale | `verify_datasets.py` checks wrong FashionIQ path and wrong Polyvore preprocessed path. | Misreports dataset readiness. | Fix paths; verify against `index_info.json`/API. |
| Validation script stale | `validate.py` expects DeepFashion2 to return `"summer shoes"`. | One false failure in an otherwise green run. | Change the query to a clothing category. |
| `/api/images` returns 404 on backend | Backend route is `/images/...`; `/api` is only a Vite proxy prefix. | Production deployments using `/api` prefix may break images. | Add a configurable base path or serve images under `/api/images` consistently. |
| Upload directory is CWD-relative | `upload_dir="data/uploads"`; `upload_path` creates it relative to the process CWD. | Running uvicorn from `backend/` creates `backend/data/uploads`. | Resolve relative to `settings.resolved_project_root`. |
| Hard-coded home directory in Polyvore code | `outfit_graph.py` and `polyvore.py` default to `Path.home() / "fashion-ai-project" / ...`. | Breaks on a different user/machine. | Use `src.config` paths. |
| No auth/rate limiting | No middleware. | Public deployment is unsafe. | Add API keys/auth and rate limiting. |
| Placeholder CORS origin | `https://fashion-ai.example.com`. | Misleading production config. | Replace or document as placeholder. |
| No CI/container | No `.github/`, no Dockerfile. | Manual, environment-dependent deployment. | Add CI and Docker. |
| Stray nested duplicate directory | `fashion-ai-project/fashion-ai-project/backend/...`. | Confusing and may be edited accidentally. | Remove or document. |
| No Git history | Directory is not a Git repo. | Cannot verify authorship, commits, or changes. | Initialise Git and commit the audited state. |

### 13.3 Data risks

- **FashionIQ captions are unused**; composed retrieval is not implemented.
- **DeepFashion2 has no colour/material metadata**; attribute queries cannot be fulfilled there.
- **Polyvore text metadata is sparse**; some items have only titles.
- **Licensing/provenance** of the three datasets is not documented in the repository. Before publication or public deployment, verify each dataset's license and citation requirements.
- **Dataset completeness**: the Polyvore graph contains items without images/embeddings. The project should define whether the graph or the image index is the source of truth.

### 13.4 Performance risks

- All three `.npy` embedding matrices total **705 MB** (375 + 146 + 184 MB); the FAISS indexes total **731 MB** (388 + 152 + 191 MB). Loading both matrices and indexes can exceed ~1.4 GB of RAM, plus the CLIP model and GPU memory.
- `similar_items` reloads the raw `.npy` matrix on every call (`np.load(self._embedding_path_for(dataset))`), which is expensive.
- `IndexFlatIP` is exact but O(N) per query; 360k is manageable, but scaling to millions requires IVF/HNSW or GPU.
- No load testing or concurrency testing was performed.

---

## 14. Viva preparation

### 14.1 The 60-second explanation

> "This project is a cross-modal fashion search engine. It uses OpenCLIP ViT-B-32 to map text, photos, and sketches into one 512-dimensional space. I precomputed embeddings for 360,438 fashion items from DeepFashion2, FashionIQ, and Polyvore, stored them in three FAISS IndexFlatIP indexes, and built a FastAPI backend plus a React frontend. A query is encoded with CLIP, searched against the indexes, merged by cosine similarity, filtered by category/attributes, and displayed with raw similarity scores. The system also has an outfit graph over Polyvore for recommendations and compatibility scoring. The main limitation is that I have not yet trained a fashion-specific model or measured Recall@K, so the next step is a proper retrieval evaluation."

### 14.2 Likely questions and strong answers

**Q1. What is novel here?**
> "The novelty is in the system integration: a single shared embedding space across three heterogeneous fashion corpora, four query modalities including sketches, query-time metadata planning, and outfit-graph recommendations. The model itself is off-the-shelf CLIP, so I do not claim a new representation-learning method."

**Q2. Did you train the model?**
> "No. I used pretrained OpenCLIP ViT-B-32 with LAION weights. There is no fine-tuning. A natural extension is to fine-tune on fashion data, or compare against FashionCLIP."

**Q3. How do you evaluate retrieval quality?**
> "Currently I have runtime verification and Playwright E2E tests, but no quantitative retrieval metric. That is the biggest gap. I would build a labelled query set and report Recall@K, mAP, and nDCG, with CLIP-only as the baseline."

**Q4. Why cosine similarity and FAISS FlatIP?**
> "CLIP embeddings are L2-normalised, so inner product equals cosine similarity. FlatIP gives exact nearest neighbours with no approximation error, which is appropriate for 360k vectors. For millions of items I would switch to IVF or HNSW."

**Q5. How does sketch search work?**
> "The sketch is converted to grayscale, polarity-normalised, binarised, cropped to the stroke bounding box, and centred on a white canvas. Then it goes through the same CLIP image encoder as a photo. There is no separate sketch model, so this is a heuristic transfer approach."

**Q6. How is multimodal fusion done?**
> "Late fusion: I encode text and image separately, take a weighted sum, and renormalise. The default weight is 0.5. It is simple and valid because both vectors are in the same space, but the weight is not learned."

**Q7. Why do text similarity scores look low (0.3)?**
> "CLIP text-image cosine scores are typically in the 0.2–0.45 range for this kind of retrieval. The UI shows the raw score and separately shows 'Relative match' relative to the top result. Relative match is not accuracy."

**Q8. What happens for an out-of-catalogue query?**
> "The relevance floor drops items below the mode-specific threshold, so a query like 'watch' against a clothing-only index returns an empty result rather than low-confidence nearest neighbours. That is intentional."

**Q9. How does category/attribute filtering work?**
> "It is a rule-based planner. It detects a fashion item intent from a dictionary, extracts colour/material/pattern/style terms, filters candidates by metadata category, and selects the highest attribute-coverage tier with at least three items. If metadata does not support the attributes, it does not over-filter."

**Q10. Why does `"red floral dress"` return only five results?**
> "Because the colour/pattern filter narrows the candidate set and the relevance floor removes low-score items. It is a precision-oriented design. The trade-off is lower recall; a future version could expose a 'strict vs relaxed' filter."

**Q11. What is the outfit graph?**
> "It is built from Polyvore outfit JSON files. Items in the same outfit are linked; cross-category peers get a bonus; recommendations combine graph co-occurrence with CLIP visual similarity. Compatibility scoring combines graph co-occurrence and mean pairwise visual similarity."

**Q12. Why are some outfit recommendations missing images?**
> "The graph contains 142,480 item IDs, but only 94,096 are in the image index. That is a data consistency gap. The fix is to filter recommendations to indexed IDs or index the missing items."

**Q13. Is this "autonomous"?**
> "The title uses 'autonomous' to mean automatic cross-modal retrieval, not an autonomous agent. There is no LLM planner or agent loop in the code. If the examiner expects agentic behaviour, that is a framing issue I should clarify."

**Q14. What are the biggest limitations?**
> "No fine-tuning, no quantitative evaluation, no ablation, full-image embeddings, heuristic attribute parsing, and a graph/index mismatch in Polyvore. The system is a strong prototype, not a validated research contribution."

**Q15. How would you scale it?**
> "Switch FlatIP to IVF/HNSW or GPU FAISS, batch/async inference, cache all modes, use a vector database with metadata filters, and move image serving to object storage/CDN."

**Q16. What is the role of `query_time_ms`?**
> "It measures the engine call for text/image/sketch, but it is hard-coded to 0 for multimodal, similar, and recommend. That is a known instrumentation gap."

**Q17. What did you verify vs assume?**
> "I verified dataset counts, index shapes, live endpoints, search results, and test counts. I did not verify retrieval accuracy, dataset licensing, or the exact provenance of the Polyvore subset; those are open items."

**Q18. Why three datasets?**
> "DeepFashion2 gives clothing categories and volume; FashionIQ gives captions and a composed-retrieval benchmark; Polyvore gives outfits and compatibility structure. Together they cover clothing, captions, and outfit relationships."

### 14.3 Questions to avoid bluffing on

If asked about any of these, answer honestly and point to future work:

- "What is your Recall@10?" → "Not measured yet."
- "What is your mAP?" → "Not measured yet."
- "How much did fine-tuning improve it?" → "I did not fine-tune."
- "What is the novelty compared to FashionCLIP?" → "FashionCLIP is a domain-trained model; my work is an integration prototype using generic OpenCLIP."
- "Did you implement FashionIQ composed retrieval?" → "No; I indexed the images, but caption-based relative retrieval is future work."
- "Is the outfit compatibility model learned?" → "No; it is a graph + visual heuristic."
- "Is the dataset licensed for redistribution?" → "I have not verified the licenses; that is an open item."

---

## 15. Demonstration plan

### 15.1 Pre-demo checklist

1. Start the backend from the project root with the project venv:
   ```bash
   cd backend
   ../venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
   ```
2. Start the frontend:
   ```bash
   cd frontend
   npm run dev
   ```
3. Confirm:
   ```bash
   curl http://127.0.0.1:8001/health
   curl http://127.0.0.1:8001/stats
   ```
4. Open `http://127.0.0.1:5174`.
5. Have a test image ready (e.g. `frontend/e2e/assets/test-image.jpg`).
6. Have a simple sketch ready, or draw one live.

### 15.2 Six-minute flow

| Time | Step | Verified query/action | What to say |
|---|---|---|---|
| 0:00 | Home page | — | "This is a cross-modal fashion search engine over 360,438 items." |
| 0:30 | Statistics tab | — | "Three datasets, 512-D embeddings, FlatIP exact cosine search." |
| 1:00 | Text search | `blue denim jacket` | "Intent=jacket, attributes=colour+material; results are Polyvore jackets." |
| 1:45 | Text search | `black leather bag` | "Category and material filter; raw cosine scores around 0.30." |
| 2:30 | Image search | Upload `test-image.jpg` | "Image→image retrieval; top score ~0.92." |
| 3:15 | Sketch search | Draw a dress silhouette | "Sketch is normalised and passed through the CLIP image encoder." |
| 4:00 | Multimodal | Upload image + `black dress` | "Late fusion of text and image embeddings." |
| 4:45 | Preview | Click a card | "Preview shows raw similarity and relative match; relative is not accuracy." |
| 5:15 | Similar / Outfit | Click Similar or Outfit on a Polyvore card | "Similar items and outfit-graph recommendations." |
| 5:45 | Limitations | — | "No fine-tuning, no Recall@K yet; next step is quantitative evaluation." |

### 15.3 Safe demo queries (verified live)

| Query | Observed behaviour |
|---|---|
| `black leather bag` | 10 total results, Polyvore bags, scores ≈0.29–0.31. |
| `blue denim jacket` | 8 total results, Polyvore jackets, scores ≈0.30–0.32. |
| `short sleeve top` (DeepFashion2) | 10 total results, DeepFashion2 tops, scores ≈0.30. |
| `sunglasses` | 10 total results, Polyvore accessories, scores ≈0.31. |
| `red floral dress` | 5 total results — use this to discuss precision/recall trade-off. |

### 15.4 Queries to avoid in a demo

- `"summer shoes"` on DeepFashion2 → empty (shoes are not in DeepFashion2).
- Very rare brands/styles → likely below the relevance floor.
- Queries expecting colour/material attributes on DeepFashion2 → metadata does not support them.

---

## 16. Next tasks and roadmap

### P0 — must fix before evaluation/viva

1. **Fix image/sketch parameter handling.**
   - Change `backend/app/api/routes/search.py` to use `Form(...)` for `top_k`, `page`, `page_size` on `/search/image` and `/search/sketch`, or change `frontend/src/api/client.ts` to send them as query parameters.
   - Add a Playwright or backend test that proves image/sketch pagination works.
2. **Reconcile README with reality.**
   - 15 tests, not 12.
   - Backend arch diagram says `:8000`; actual is `:8001`.
   - Remove/replace "per-dataset score normalization" wording; ranking is raw cosine.
   - Remove "metadata does not affect ranking"; metadata filtering now exists.
   - Remove "category filtering is client-side"; no category filter UI exists, and intent filtering is server-side.
   - Update the "12/12 Playwright" claim.
3. **Fix `scripts/verify_datasets.py`.**
   - FashionIQ path: `datasets/FashionIQ/fashionIQ_dataset/images`.
   - Polyvore preprocessed check: use `datasets/Polyvore/polyvore_marqo_metadata.json`.
4. **Fix `scripts/validate.py`.**
   - Replace `"summer shoes"` with a DeepFashion2 clothing query, e.g. `"short sleeve top"`.
   - Re-run and confirm 43/43.
5. **Add `pydantic-settings` to `requirements.txt`.**
6. **Fix setup scripts.**
   - Create `datasets/DeepFashion2/train/image`, `train/annos`, `datasets/FashionIQ/fashionIQ_dataset/images`, `datasets/Polyvore/images`.
   - Add `npm install` for the frontend.
7. **Filter outfit recommendations to indexed item IDs.**
   - Or index the missing 48,384 Polyvore graph items.
   - Add a test that every recommended ID resolves to an image.

### P1 — should add for a credible evaluation

8. **Build a retrieval evaluation set.**
   - 100–300 text queries with relevance judgements (at least binary).
   - Report Recall@1/5/10, mAP@10, nDCG@10.
   - Include CLIP-only, metadata-filtered, and multimodal variants.
9. **Add a CLIP-only baseline and an ablation.**
   - Without intent filter, without attribute filter, without floors.
   - With/without multimodal fusion.
10. **Compare OpenCLIP vs FashionCLIP** on the same query set.
11. **Implement FashionIQ relative-caption retrieval** (reference image + caption modification) and compare with a CLIP4Cir-style baseline.
12. **Use DeepFashion2 bounding boxes** to generate garment crops and compare whole-image vs crop embeddings.
13. **Add query-time instrumentation** for multimodal/similar/recommend.
14. **Add backend tests** with pytest: `SearchService`, `image_utils`, `outfit_graph`, `faiss_index`, API routes.
15. **Add CI** (lint + backend tests + Playwright) and a Dockerfile/compose.
16. **Add dataset/category filter UI** or remove the unused utility and stale README claim.
17. **Document dataset provenance and licenses**.

### P2 — production/scale improvements

18. Switch to IVF/HNSW or GPU FAISS for >1M items.
19. Cache image/sketch/multimodal results.
20. Move image serving to object storage/CDN.
21. Add authentication, rate limiting, and request quotas.
22. Add structured metrics (Prometheus/OpenTelemetry) and dashboards.
23. Add personalisation with explicit user consent and a recommender baseline.
24. Add a proper model card and data card.

---

## 17. Final deliverables checklist

| # | Deliverable | Where it is in this report | Status |
|---|---|---|---|
| 1 | Complete audit report | This document | ✅ |
| 2 | Executive verdict and claim reconciliation | §0, Appendix A | ✅ |
| 3 | Architecture diagrams (system, component, data flow, sequence) | §5.1–5.5 | ✅ |
| 4 | Feature audit matrix | §6 | ✅ |
| 5 | AI/ML methodology description | §7 | ✅ |
| 6 | Dataset, embedding, and index inventory | §8 | ✅ |
| 7 | Implementation progress table | §9 | ✅ |
| 8 | Testing and runtime verification evidence | §10 | ✅ |
| 9 | Literature survey with references | §11 | ✅ |
| 10 | Comparison with existing approaches | §12 | ✅ |
| 11 | Limitations and risk register | §13 | ✅ |
| 12 | Viva Q&A pack | §14 | ✅ |
| 13 | Demo script and next-task roadmap | §15–16 | ✅ |

---

## Appendix A: README claim reconciliation

| README claim | Verified reality | Verdict |
|---|---|---|
| "12/12 Playwright E2E tests green" | `frontend/e2e/ui.spec.ts` contains **15** tests. | **Stale** |
| Architecture diagram says backend `:8000` | Backend config and runtime use **`:8001`**; README §7 correctly says 8001. | **Inconsistent** |
| "per-dataset score normalization → configurable weights" | `_balance_datasets` now sorts by **raw cosine**; weights only break ties. | **Stale** |
| "Metadata does not affect ranking" | `_parse_text_query`, `_matches_category`, `_select_by_attributes` filter candidates by metadata before ranking. | **Stale** |
| "Category filtering is a client-side post-filter" | No category filter UI exists; `filterByCategories` is unused. Intent filtering is server-side. | **Stale** |
| "FashionIQ captions are not yet used for retrieval" | True. Captions are stored but not used. | **Accurate** |
| "Outfit features are API-complete but UI exposes only /recommend" | True. | **Accurate** |
| "`query_time_ms` is 0.0 for multimodal/similar/recommend" | True, and also for outfit endpoints. | **Accurate** |
| "Image search ~180 ms; sketch ~150 ms; multimodal ~225 ms" | Live checks: image ~137 ms, sketch ~84 ms, multimodal `query_time_ms=0.0` (not measured). | **Stale/approximate** |
| "Backend cold start ~33 s" | Not re-measured. | **Unverified** |
| "Real retrieval ... all scores real" | True; scores are raw cosine. | **Accurate** |
| "4 search modes" | True: Text, Image, Sketch, Multimodal. | **Accurate** |
| "360,438 products" | True: 191,961 + 74,381 + 94,096. | **Accurate** |
| "12/12" in §10 | Same stale claim. | **Stale** |
| "FashionIQ ... captions ... stored as metadata" | True: 21,063 of 74,381 records have captions. | **Accurate** |

---

## Appendix B: Evidence index

### B.1 Backend

| File | Key symbols | Used for |
|---|---|---|
| `backend/app/main.py` | `app`, `lifespan`, `setup_monitoring`, routers | App startup, middleware, routes |
| `backend/app/core/config.py` | `BackendSettings`, floors, limits, `settings` | All thresholds and defaults |
| `backend/app/core/exceptions.py` | `AppException`, `error_response`, handlers | Standardised errors |
| `backend/app/core/middleware.py` | `UploadSizeLimitMiddleware` | Upload size guard |
| `backend/app/core/monitoring.py` | `RequestTimingMiddleware`, `get_gpu_stats` | Timing, GPU stats |
| `backend/app/api/routes/search.py` | `search_text`, `search_image`, `search_sketch`, `search_multimodal` | Search endpoints; Query/Form bug |
| `backend/app/api/routes/recommend.py` | `recommend`, `similar`, `outfit_similar`, `outfit_compatibility`, `fill_in_the_blank` | Recommendation endpoints |
| `backend/app/api/routes/datasets.py` | `list_datasets`, `stats`, `embedding_status`, `cache_stats` | Stats endpoints |
| `backend/app/api/routes/health.py` | `health` | Health endpoint |
| `backend/app/api/routes/images.py` | `serve_image`, `_resolve_image_path` | Image serving, path traversal |
| `backend/app/api/routes/upload.py` | `upload_image` | Upload endpoint |
| `backend/app/services/search_service.py` | `_parse_text_query`, `_detect_text_intent`, `_parse_attributes`, `_select_by_attributes`, `_balance_datasets`, `_apply_min_score`, `search_text`, `search_image`, `search_sketch`, `search_multimodal`, `similar_items` | Core retrieval behaviour |
| `backend/app/services/recommendation_service.py` | `recommend_compatible`, `score_compatibility`, `fill_in_the_blank`, `similar_outfits` | Outfit intelligence |
| `backend/app/services/cache_service.py` | `ResponseCache` | LRU/TTL cache |
| `backend/app/utils/image_utils.py` | `decode_image`, `enforce_upload_size`, `preprocess_sketch` | Image validation and sketch normalisation |
| `backend/app/schemas/requests.py` | `TextSearchRequest`, `RecommendRequest`, `SimilarRequest` | Request contracts |
| `backend/app/schemas/responses.py` | `SearchResponse`, `PaginationMeta`, `HealthResponse` | Response contracts |

### B.2 Library

| File | Key symbols | Used for |
|---|---|---|
| `src/models/clip_wrapper.py` | `CLIPModelWrapper.encode_text`, `encode_image`, `encode_texts`, `encode_images` | CLIP embeddings |
| `src/indexing/faiss_index.py` | `FAISSIndex.build`, `search`, `save`, `load`, `size` | FAISS index |
| `src/retrieval/search.py` | `SemanticSearchEngine.search_by_text`, `search_by_image`, `search_by_embedding`, `_search_all` | Multi-index retrieval |
| `src/retrieval/outfit_graph.py` | `OutfitGraph.recommend_for_item`, `score_compatibility`, `fill_in_the_blank`, `similar_outfits` | Outfit graph |
| `src/embeddings/generator.py` | `EmbeddingGenerator.generate`, `generate_incremental` | Offline embedding generation |
| `src/datasets/deepfashion2.py` | `DeepFashion2Dataset`, `load_deepfashion2_metadata` | DeepFashion2 loader |
| `src/datasets/fashioniq.py` | `FashionIQDataset`, `load_fashioniq_metadata` | FashionIQ loader |
| `src/datasets/polyvore.py` | `PolyvoreDataset`, `load_polyvore_metadata` | Polyvore loader |
| `src/config.py` | `get_config`, `Paths`, `ModelConfig`, `FAISSConfig` | YAML config loader |

### B.3 Frontend

| File | Key symbols | Used for |
|---|---|---|
| `frontend/src/pages/HomePage.tsx` | `HomePage`, `openPreview`, `closePreview`, deep-link effect | Search UX |
| `frontend/src/pages/StatsPage.tsx` | `StatsPage`, `DonutChart` | Stats dashboard |
| `frontend/src/hooks/useSearch.ts` | `useSearch`, `doSearch`, `goToPage`, `history` | Search state |
| `frontend/src/api/client.ts` | `searchText`, `searchImage`, `searchSketch`, `searchMultimodal`, `getStats`, `getSimilarItems`, `recommendOutfit` | API client |
| `frontend/src/api/types.ts` | `getApiBase`, `getImageUrl`, response types | API base and image URL |
| `frontend/src/components/ProductCard.tsx` | `ProductCard` | Result card, score display, actions |
| `frontend/src/components/ProductPreview.tsx` | `ProductPreview` | Preview modal |
| `frontend/src/components/ResultsList.tsx` | `ResultsList` | Grid, pagination, empty state |
| `frontend/src/components/SketchCanvas.tsx` | `SketchCanvas` | Drawing input |
| `frontend/src/components/SearchModes.tsx` | `SearchModes` | Four mode tabs |
| `frontend/src/components/ImageUploader.tsx` | `ImageUploader` | Image input |
| `frontend/src/utils/categories.ts` | `getItemCategory`, `getCategoryList`, `filterByCategories` | Category helpers (filter unused) |
| `frontend/e2e/ui.spec.ts` | 15 Playwright tests | E2E coverage |

### B.4 Configuration and data

| File | Used for |
|---|---|
| `configs/config.yaml` | Model, embedding, FAISS, dataset paths |
| `requirements.txt` | Python dependencies (missing `pydantic-settings`) |
| `frontend/package.json` | Frontend dependencies and scripts |
| `frontend/vite.config.ts` | Port 5174, `/api` and `/images` proxy to 8001 |
| `frontend/playwright.config.ts` | Test base URL, workers, timeout |
| `data/deepfashion2_metadata.json` | 191,961 records |
| `data/fashioniq_metadata.json` | 74,381 records, 21,063 captioned |
| `datasets/Polyvore/polyvore_marqo_metadata.json` | 94,096 items |
| `embeddings/*/index_info.json` | Index type and counts |
| `benchmark_report.json` | Timing report (dated 2026-07-29, predates current filters) |

---

## Appendix C: Commands run and observed results

### C.1 Health, stats, datasets

```bash
curl -s http://127.0.0.1:8001/health
curl -s http://127.0.0.1:8001/stats
curl -s http://127.0.0.1:8001/datasets
curl -s http://127.0.0.1:8001/embedding-status
curl -s http://127.0.0.1:8001/openapi.json
```

Observed:

```text
health: status=ok, gpu_available=true, gpu_name=NVIDIA GeForce RTX 3050 Ti Laptop GPU,
        loaded_datasets=[deepfashion2, fashioniq, polyvore], embedding_dim=512,
        faiss_index_type=FlatIP
stats:  total_items=360438, total_datasets=3
datasets: deepfashion2=191961, fashioniq=74381, polyvore=94096
embedding-status: [191961,512], [74381,512], [94096,512]
openapi: 17 paths (search, recommend, outfit, images, upload, status)
```

### C.2 Index metadata

```bash
cat embeddings/faiss/index_info.json
cat embeddings/fashioniq/faiss/index_info.json
cat embeddings/polyvore/faiss/index_info.json
ls -lh embeddings/faiss embeddings/fashioniq/faiss embeddings/polyvore/faiss
```

Observed: `Flat`/`flat`, 191,961 / 74,381 / 94,096 vectors, 512-D; index dirs 388 MB / 152 MB / 191 MB.

### C.3 Metadata counts

```python
# /tmp/audit_meta.py
DF2 total 191961 records 191961 skipped 0
FIQ total 74381 captioned 21063 records 74381
PV count 94096
PV item keys ['item_id', 'image_path', 'category', 'text']
```

### C.4 Live searches

```python
# /tmp/audit_live2.py
text:red floral dress | status 200 | n 4 | total 5 | qms 100.5 | qtype text
   126805550_1 polyvore 0.305 Day Dresses
   126981608_1 polyvore 0.297 Day Dresses
   B008006EU2 fashioniq 0.260 ['dress']
text:black leather bag | status 200 | n 4 | total 10 | qms 88.3 | qtype text
   147843532_4 polyvore 0.309 Shoulder Bags
text:blue denim jacket | status 200 | n 4 | total 8 | qms 81.4 | qtype text
text:sunglasses | status 200 | n 4 | total 10 | qms 44.4 | qtype text
text df2 shirt | status 200 | n 4 | total 10 | qms 98.7 | qtype text
```

```python
# /tmp/audit_modes.py
image status 200 | qtype image | total 19 | qms 137.1 | top 0.917
multimodal status 200 | qtype multimodal | total 5 | qms 0.0 | top 0.739
sketch (photo) status 422 | EmptySketch
```

```python
# /tmp/audit_sketch.py
sketch (synthetic dress) status 200 | qtype sketch | total 30 | qms 83.8 | top 0.789
```

```python
# /tmp/audit_paging.py
form-only:     items 19, page_size 30, total 19
query-params:  items 2,  page_size 2,  total 5
```

### C.5 Outfit graph

```python
# /tmp/audit_graph.py
outfits 21889, items 142480, compat 7076

# /tmp/audit_graph2.py
meta items 94096, graph items 142480
graph in meta 94096, graph missing from meta/index 48384
meta missing from graph 0
sample recs 1000, missing from index 333
```

### C.6 Validation

```bash
venv/bin/python scripts/validate.py
```

Observed:

```text
RESULTS: 42 passed, 1 failed out of 43 tests
FAIL: df2 search returns items   (query "summer shoes" against DeepFashion2)
```

### C.7 Dataset verification

```bash
venv/bin/python scripts/verify_datasets.py --verbose
```

Observed:

```text
DeepFashion2: 191961 images, preprocessed YES
FashionIQ:    0 images, "RAR DOWNLOADED (not extracted)"   <-- stale path
Polyvore:     94096 images, "Preprocessed: NO"              <-- stale path
Total images found: 286,057                                  <-- undercount
```

### C.8 Environment

```text
Python 3.12.3
pydantic_settings 2.14.2 (installed, but absent from requirements.txt)
Backend: http://127.0.0.1:8001
Frontend: http://127.0.0.1:5174
GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4095 MB total
```

---

## Final statement

The project is a **credible, working engineering prototype** with real data, a real model, a real vector index, and a real UI. Its strongest parts are the end-to-end integration, the four-modality search experience, the API hardening, and the outfit-graph features. Its weakest parts are the absence of training, the absence of quantitative evaluation, and several stale claims/scripts that overstate readiness.

For a college evaluation, the correct framing is:

> "A cross-modal fashion retrieval system built on pretrained OpenCLIP and FAISS, integrating three fashion corpora and four query modalities, with a FastAPI backend and React frontend. The system is functional and tested end-to-end; future work is to fine-tune a fashion-specific model and evaluate retrieval quality with Recall@K/mAP."

That framing is defensible, honest, and supported by the evidence in this report.
