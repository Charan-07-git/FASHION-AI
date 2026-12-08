# ARCHITECTURE, WORKFLOW & PROPOSED SOLUTION

**Project:** *Autonomous Cross-Modal Fashion Retrieval Using Vision-Language Foundation Models*

**Repository:** `\\wsl$\Ubuntu-24.04\home\charancherry\fashion-ai-project`
(WSL path: `/home/charancherry/fashion-ai-project`)

**Document purpose:** A code-grounded technical explanation for college project evaluation. Every architecture claim below is traced to an existing file, class, function, API route, configuration value, or verified runtime observation. Planned or unimplemented features are labelled as such and are never presented as working.

**Read-only declaration:** No application file, dataset, embedding, index, configuration, or dependency was modified, deleted, installed, staged, or committed. The only file created is this document. Evidence comes from source inspection plus read-only `GET`/`POST` verification requests against the running system.

### Status legend

| Label | Meaning |
|---|---|
| **Implemented** | Code exists, is wired into the running system, and was exercised successfully. |
| **Partial** | Works, but with a meaningful limitation, inconsistency, or missing integration. |
| **API-only** | Backend endpoint exists and works, but the frontend does not expose it. |
| **Proposed** | Described as a future feature; no working code path. |
| **Defect** | Code exists but behaves incorrectly or contradicts its own contract. |

---

## 0. Evidence base and verified system facts

| Fact | Verified value | Source |
|---|---|---|
| Backend | FastAPI on `http://127.0.0.1:8001`, version `0.1.0`, profile `development` | `backend/app/core/config.py` (`port: int = 8001`), live `GET /health` |
| Frontend | React + Vite + TypeScript on `http://127.0.0.1:5174` | `frontend/vite.config.ts` (`port: 5174`, `strictPort: true`) |
| Vision-language model | OpenCLIP `ViT-B-32`, pretrained `laion2b_s34b_b79k`, 512-D, fp16 on CUDA | `configs/config.yaml` (`model:`), `src/models/clip_wrapper.py` |
| Vector index | FAISS `IndexFlatIP` (inner product = cosine on L2-normalised vectors) | `src/indexing/faiss_index.py` (`FAISSIndex.build`), `GET /health` (`faiss_index_type: FlatIP`) |
| Corpora | DeepFashion2 **191,961** + FashionIQ **74,381** + Polyvore **94,096** = **360,438** items | live `GET /health` `dataset_stats`, index directories |
| Outfit graph | Polyvore graph: **142,480** item IDs, **21,889** outfits, **7,076** compatibility rows | `src/retrieval/outfit_graph.py`, on-disk graph artefacts |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4095 MB total, ~3411 MB used | live `GET /health` |
| Response cache | In-process LRU, size 512, TTL 300 s, text search only | `backend/app/services/cache_service.py`, `search_service.search_text` |
| Relevance floors | text `0.30`, intent `0.28`, attribute-verified `0.24`, image `0.70`, sketch `0.55`, multimodal `0.50` | `backend/app/core/config.py` |
| Default result counts | backend `top_k=30`, `page_size=30`, max page size 200, top-k limit 100 | `backend/app/core/config.py` |
| Live health snapshot | 3 datasets loaded, 512-D, cache hit-rate `0.747` (68 hits / 23 misses) | live `GET /health` at audit time |

**Verified live query used as the worked example throughout this document**

Request: `POST /search/text` with `{"text": "black casual sneakers", "top_k": 30, "page": 1, "page_size": 30}`.
Observed: `query_time_ms = 5148.57`, `total_results = 27`, `pagination.total_pages = 1`, all 27 items from Polyvore with `metadata.category = "Sneakers"`, scores from `0.29210` (top) to `0.24180` (last), `score_meaning = "cosine_similarity"`.

> This single query is useful evidence because it exercises intent detection (`sneaker`), attribute extraction (`color: black`, `style: casual`), deep candidate pooling, metadata filtering, floor selection, balancing, pagination, and image-URL injection in one request.

---

## 1. Full system architecture

### 1.1 Architectural style

The project is a **single-machine, three-tier retrieval application**, not a microservice cluster:

1. **Offline pipeline (Python scripts + `src/` library):** reads the three raw datasets, produces metadata JSON, CLIP image embeddings (`.npy`), and FAISS index files on disk.
2. **Online backend (FastAPI, `backend/app`):** loads the CLIP model and all three FAISS indexes into one process at startup, then serves search, similarity, recommendation, dataset, image, and upload endpoints.
3. **Frontend (React 19 + Vite, `frontend/src`):** a single-page app with a search view and a stats view, calling the backend over HTTP and rendering result cards with images served by the backend.

There is no database, no message queue, no container orchestration, and no authentication layer. The "vector database" is FAISS index files loaded into RAM; the "catalogue" is the metadata lists stored beside each index.

### 1.2 Layer-by-layer component inventory

| Layer | Component | File / symbol | Responsibility |
|---|---|---|---|
| Presentation | App shell, tabs | `frontend/src/App.tsx`, `components/Layout.tsx` | Switch between `search` and `stats` views |
| Presentation | Search page | `frontend/src/pages/HomePage.tsx` | Mode tabs (text/image/sketch/multimodal), deep links (`?similar=`, `?dataset=`, `?recommend=`), preview history |
| Presentation | State hook | `frontend/src/hooks/useSearch.ts` | `SearchMode`, loading/error state, 10-item localStorage history, pagination (`doSearch`, `goToPage`) |
| Presentation | API client | `frontend/src/api/client.ts` | `searchText/Image/Sketch/Multimodal`, `getSimilarItems`, `recommendOutfit`, `getHealth/Stats/Datasets`, timeouts |
| Presentation | Result rendering | `components/ResultsList.tsx`, `ProductCard.tsx`, `ProductPreview.tsx` | Grid, pagination bar, score badge/bar, dataset badge, modal preview |
| HTTP/API | FastAPI app | `backend/app/main.py` | Lifespan startup (`search_service.initialize()`), CORS, monitoring, upload-size middleware, exception handlers, router registration |
| HTTP/API | Search routes | `backend/app/api/routes/search.py` | `/search/text`, `/search/image`, `/search/sketch`, `/search/multimodal`, `/search/embedding` |
| HTTP/API | Recommendation routes | `backend/app/api/routes/recommend.py` | `/similar`, `/recommend`, `/fill-in-the-blank`, `/compatibility`, `/similar-outfits` |
| HTTP/API | Support routes | `routes/health.py`, `routes/datasets.py`, `routes/images.py`, `routes/upload.py` | `/health`, `/stats`, `/datasets`, `/embedding-status`, `/images/{dataset}/{item_id}`, `/upload` |
| Service | Search orchestration | `backend/app/services/search_service.py` | Intent/attribute parsing, deep pooling, metadata filtering, balancing, floors, caching, pagination, image URLs |
| Service | Recommendation orchestration | `backend/app/services/recommendation_service.py` | Graph + visual hybrid scoring, FITB, compatibility, similar outfits |
| Service | Cache | `backend/app/services/cache_service.py` | Thread-safe LRU + TTL response cache |
| Retrieval core | Semantic engine | `src/retrieval/search.py` (`SemanticSearchEngine`) | Encodes query, searches every loaded index, merges and sorts by score |
| Retrieval core | Outfit graph | `src/retrieval/outfit_graph.py` (`OutfitGraph`) | Item→compatible-item relations, outfits, Jaccard similarity |
| Indexing | FAISS wrapper | `src/indexing/faiss_index.py` (`FAISSIndex`) | `build` (FlatIP or IVF), `search`, `save`, `load`, item-id/metadata bookkeeping |
| Model | CLIP wrapper | `src/models/clip_wrapper.py` (`CLIPModelWrapper`) | OpenCLIP load, image/text encoding, L2 normalisation, fp16 |
| Offline | Dataset loaders | `src/datasets/deepfashion2.py`, `fashioniq.py`, `polyvore.py` | PyTorch `Dataset` objects over images + metadata |
| Offline | Embedding generator | `src/embeddings/generator.py` (`EmbeddingGenerator`) | Batched encoding with periodic checkpointing and resume |
| Offline | Scripts | `scripts/preprocess_deepfashion2.py`, `generate_fashioniq_embeddings.py`, `run_polyvore_embeddings.py`, `run_embeddings.py`, `build_index.py` | Reproducible dataset → embeddings → index builds |
| Config | Central YAML + typed loaders | `configs/config.yaml`, `src/config.py`, `backend/app/core/config.py` | Model, paths, FAISS, search defaults, floors, cache |

### 1.3 Runtime request lifecycle (generic)

1. React calls `getApiBase()` (`frontend/src/api/types.ts`). On `127.0.0.1` it returns `http://127.0.0.1:8001` directly; otherwise it returns `/api`, which the Vite dev proxy rewrites to the backend.
2. The relevant FastAPI route validates the request (Pydantic model for JSON; `File`/`Form`/`Query` for uploads).
3. `search_service` converts the query into an embedding through the shared `CLIPModelWrapper`.
4. `SemanticSearchEngine._search_all()` queries each loaded `FAISSIndex`, wraps hits as `SearchResultItem`, and sorts by raw cosine.
5. `SearchService` applies mode-specific post-processing: metadata intent filter, attribute filter, dataset balancing, absolute score floor, pagination, image-URL injection.
6. FastAPI serialises a `SearchResponse`; React renders `ResultsList` → `ProductCard`; card images resolve through `metadata.image_url` (`/images/{dataset}/{item_id}`) or `getImageUrl()` (`/api/images/{dataset}/{item_id}`), both served by the backend through the Vite proxy in development.

### 1.4 Full architecture diagram

```mermaid
flowchart TB
    subgraph Client["Client tier - browser"]
        UI["React SPA<br/>App.tsx / HomePage.tsx"]
        HOOK["useSearch.ts<br/>modes, history, pagination"]
        API["api/client.ts<br/>searchText / Image / Sketch / Multimodal"]
        CARD["ResultsList.tsx<br/>ProductCard / ProductPreview"]
    end

    subgraph Server["Backend tier - FastAPI process (port 8001)"]
        MW["Middleware<br/>CORS, upload limit, monitoring"]
        R1["routes/search.py<br/>/search/text|image|sketch|multimodal|embedding"]
        R2["routes/recommend.py<br/>/similar /recommend /fill-in-the-blank"]
        R3["routes/datasets.py + health.py<br/>/datasets /stats /embedding-status /health"]
        R4["routes/images.py + upload.py<br/>/images/{dataset}/{id} /upload"]
        SVC["SearchService<br/>intent + attributes + deep pool<br/>balance + floor + pagination + cache"]
        REC["RecommendationService<br/>graph + visual hybrid"]
        CACHE["ResponseCache (LRU/TTL)<br/>text search only"]
    end

    subgraph Core["Retrieval core - imported Python package src/"]
        ENG["SemanticSearchEngine<br/>encode + multi-index search + merge"]
        CLIP["CLIPModelWrapper<br/>OpenCLIP ViT-B-32 512-D fp16"]
        FAISS["FAISSIndex<br/>IndexFlatIP"]
        GRAPH["OutfitGraph<br/>Polyvore co-occurrence"]
    end

    subgraph Store["Storage tier - local disk"]
        IDX[("FAISS index.faiss + item_ids.pkl<br/>+ metadata.pkl + index_info.json")]
        EMB[("embeddings/*.npy")]
        IMG[("datasets/... image files")]
        META[("metadata JSON")]
    end

    subgraph Offline["Offline pipeline - not running during a request"]
        PRE["preprocess_deepfashion2.py"]
        GEN["EmbeddingGenerator<br/>run_embeddings / fashioniq / polyvore"]
        BLD["build_index.py / FAISSIndex.build"]
    end

    UI --> HOOK --> API
    API -->|"HTTP JSON / multipart"| MW
    MW --> R1 & R2 & R3 & R4
    R1 --> SVC
    R2 --> REC
    R3 --> SVC
    SVC --> CACHE
    SVC --> ENG
    REC --> GRAPH
    REC --> ENG
    R4 --> IMG
    ENG --> CLIP
    ENG --> FAISS
    FAISS --> IDX
    FAISS --> META
    REC --> EMB
    R1 -->|"SearchResponse JSON"| API
    API --> CARD
    CARD -->|"GET /images/... via Vite proxy"| R4
    PRE --> GEN --> BLD
    GEN --> EMB
    BLD --> IDX
    PRE --> META
```

### 1.5 Verified architectural properties and honest limits

| Property | Reality |
|---|---|
| Model hosting | In-process. The CLIP model is instantiated inside the API process by `SearchService.initialize()` at startup. |
| Multi-dataset search | True: one query embedding is searched against all three indexes, then merged. `_search_all()` pops any stale `dataset` key from metadata and re-stamps the source dataset. |
| Index type | Flat inner-product only. `configs/config.yaml` says `index_type: "Flat"`; `build_index.py` mentions `IVF100,Flat`, but the deployed indexes report `Flat`/`flat` through `/health`. |
| Score semantics | Raw cosine similarity in `[-1, 1]`, exposed unchanged. The UI's "relative match" is `score / top_score`, not accuracy. |
| Scaling | Brute-force Flat search over 360k vectors in RAM. Works on one GPU workstation; no sharding, replication, or approximate index is active. |
| Security | No authentication or authorisation. CORS is an explicit origin allow-list, no wildcard. Upload size and decodability are enforced. |
| Persistence of queries | Text history is stored in browser `localStorage` (10 entries). The server cache is in-memory and lost on restart. |
| "Autonomous" | The word appears in the project title/UI framing. There is no autonomous agent, planning loop, or self-directed behaviour in the code. Cross-modal retrieval itself is fully automatic. |
---

## 2. End-to-end workflows

Four user-facing workflows share one embedding space and one FAISS layer. Only the **query encoder, the preprocessing, and the post-filters** differ.

### 2.A Text → image retrieval

**Entry point:** `HomePage.tsx` text mode → `useSearch.doSearch("text", text)` → `client.searchText(text, 30, selectedDatasets, page, pageSize)`.

| # | Stage | What actually happens (code-level) |
|---|---|---|
| 1 | **Input** | `POST /search/text` with JSON `{"text": "...", "top_k": 30, "datasets": ["deepfashion2","fashioniq","polyvore"], "page": 1, "page_size": 30}`. Validated by `TextSearchRequest`; `routes/search.py::search_text` delegates to `search_service.search_text`. |
| 2 | **Preprocess** | `_parse_text_query()` builds a `_TextQueryPlan`: (a) `_detect_text_intent()` scans `_TEXT_INTENTS` with word-bounded regexes; the **longest matching term wins**, so "sneakers" beats the generic "shoe"; (b) `_parse_attributes()` extracts colour/material/pattern/style/brand groups from `_ATTRIBUTE_TERMS`; (c) `_rewrite_query_for_clip()` normalises CLIP-weak words (`chappal→sandal`, `jumper→sweater`, `frock→dress`, `bootie→boots`, `trainer→sneakers`). |
| 3 | **Model** | `SemanticSearchEngine.search_by_text()` → `CLIPModelWrapper.encode_text()` → `open_clip.get_tokenizer("ViT-B-32")` (77-token context) → `model.encode_text()` under `torch.no_grad()`. fp16 on CUDA, float32 on CPU. |
| 4 | **Embedding** | Output is L2-normalised inside `encode_texts()` (`emb / emb.norm(...)`) → `(512,)` float32. Because vectors are unit length, inner product equals cosine similarity. |
| 5 | **Similarity** | Cosine similarity between the 512-D text vector and every indexed image vector. |
| 6 | **Vector search** | `search_depth = min(max(top_k*60, 2000), 3000)` when an intent is recognised, else `top_k`. `_search_all()` calls `FAISSIndex.search()` per dataset: query reshaped and re-normalised (`faiss.normalize_L2`), `k = min(top_k, index.ntotal)`, `IndexFlatIP.search()`. Hits from all three indexes are merged and globally sorted by score. |
| 7 | **Ranking** | (a) If an intent exists, candidates are filtered by `_matches_category()` against `category`, `category_group`, `categories`, or fallback `text`; (b) if attributes exist, `_select_by_attributes()` keeps the highest attribute-coverage tier with at least `_ATTRIBUTE_MIN_RESULTS = 3` items, falling back instead of over-filtering; (c) `_balance_datasets()` sorts by `(score, dataset_weight)` and cuts to `top_k`; (d) `_apply_min_score()` drops items below `0.30` (plain), `0.28` (intent), or `0.24` (intent + attributes); (e) result set is cached under `cache.make_key(prefix="text", text, top_k, datasets)`. |
| 8 | **Results** | `_build_pagination()` slices `items[(page-1)*page_size : page*page_size]` and reports `total_results`, `total_pages`, `has_next`, `has_previous`. `_add_image_urls()` injects `metadata.image_url = /images/{dataset}/{item_id}`. Response: `SearchResponse`. On a cache hit, `query_time_ms` is reported as `0.0`. |
| 9 | **Display** | `ResultsList` renders rank, `ProductCard` grid, dataset badge, score badge and bar. The UI's "relative match" percentage is `score / top_score`; the raw cosine is the ranked score. |

```mermaid
flowchart LR
    A["User text<br/>'black casual sneakers'"] --> B["POST /search/text<br/>JSON: text, top_k, datasets, page"]
    B --> C["_parse_text_query<br/>intent + attributes + rewrite"]
    C --> D["CLIP tokenizer<br/>77 tokens"]
    D --> E["CLIP text encoder<br/>ViT-B-32"]
    E --> F["L2 normalise<br/>512-D unit vector"]
    F --> G["FAISS IndexFlatIP<br/>per dataset"]
    G --> H["Merge + sort<br/>raw cosine"]
    H --> I{"Intent<br/>detected?"}
    I -->|"yes"| J["metadata category filter"]
    I -->|"no"| K["no category filter"]
    J --> L{"Attributes<br/>detected?"}
    K --> L
    L -->|"yes"| M["attribute coverage tier"]
    L -->|"no"| N["skip attribute tier"]
    M --> O["balance + floor<br/>0.24 / 0.28 / 0.30"]
    N --> O
    O --> P["paginate + image_url"]
    P --> Q["SearchResponse JSON"]
    Q --> R["React grid + score badge"]
```

**Verified example result (same query):** 27 items survived filtering; top item `132769509_2`, score `0.29210`, category `Sneakers`, text "rick owens black white sole adidas edition sneakers"; the 27th item scored `0.24180`. All survivors were Polyvore because Polyvore is the only corpus with footwear categories **and** colour/style words in metadata.

### 2.B Real image → similar image retrieval

**Entry point:** `HomePage.tsx` image mode → `client.searchImage(file, 30, page, pageSize)`.

| # | Stage | What actually happens (code-level) |
|---|---|---|
| 1 | **Input** | `POST /search/image` as `multipart/form-data`: `file` plus `top_k`, `page`, `page_size` appended by the client. The route declares those three as **`Query`** parameters, so FastAPI ignores the form fields (see §7 defect). Effective values are always the defaults `top_k=30`, `page=1`, `page_size=30`. |
| 2 | **Preprocess** | `enforce_upload_size()` rejects payloads above `max_upload_size_mb = 10` with HTTP 413. `decode_image()` runs `Image.verify()`, reopens the stream, fully decodes and converts to RGB; empty or corrupt files raise `ValidationError` (HTTP 422). |
| 3 | **Model** | `search_service.search_image()` → `SemanticSearchEngine.search_by_image()` → `CLIPModelWrapper.encode_images([image])` → `model.preprocess` (resize/short-side, center crop 224×224, tensor normalisation). |
| 4 | **Embedding** | `model.encode_image(batch)` → L2 normalisation → `(512,)` float32. |
| 5 | **Similarity** | Cosine similarity between the query photo embedding and indexed image embeddings. |
| 6 | **Vector search** | `_search_all(query, top_k=30)` queries all three `IndexFlatIP` indexes and merges hits. |
| 7 | **Ranking** | No intent or attribute filtering: the query has no words. `_balance_datasets()` + `_apply_min_score(..., min_similarity_image = 0.70)`. This floor is deliberately high because photo→photo CLIP scores are typically 0.75–0.92. |
| 8 | **Results** | `_build_pagination()` with server-side `page=1`/`page_size=30` (because the client's form values were ignored). `total_results` reflects only items above the floor, so an unrelated photo can legitimately return an empty list. |
| 9 | **Display** | Cards show the nearest catalogue photos. The pagination controls are rendered, but pressing them re-sends the same ignored form fields, so page stays 1 — a real integration defect, not a UI illusion. |

```mermaid
flowchart LR
    A["User photo upload"] --> B["POST /search/image<br/>multipart form"]
    B --> C["enforce_upload_size<br/>max 10 MB (413)"]
    C --> D["decode_image<br/>verify + full decode + RGB (422)"]
    D --> E["CLIP image preprocess<br/>224x224 tensor"]
    E --> F["CLIP image encoder<br/>ViT-B-32"]
    F --> G["L2 normalise<br/>512-D unit vector"]
    G --> H["FAISS IndexFlatIP<br/>all 3 datasets"]
    H --> I["Merge + sort by cosine"]
    I --> J["balance datasets"]
    J --> K["floor 0.70"]
    K --> L["paginate (defaults only)"]
    L --> M["SearchResponse JSON"]
    M --> N["React image grid"]
```
### 2.C Hand-drawn sketch → image retrieval

**Entry point:** `HomePage.tsx` sketch mode → `client.searchSketch(file, 30, page, pageSize)`.

| # | Stage | What actually happens (code-level) |
|---|---|---|
| 1 | **Input** | `POST /search/sketch` as multipart. The client sends `file`, `top_k`, `page`, `page_size`; like image search, the route reads the last three from `Query`, so they are ignored and defaults apply (`30`, `1`, `30`). |
| 2 | **Preprocess** | Upload size check + `decode_image()` as in §2.B. Then `preprocess_sketch()` in `backend/app/utils/image_utils.py`: convert to grayscale → classify strokes as `gray < 128` → if the assumed background is the smaller class, invert polarity (supports light-on-dark sketches) → compute `stroke_ratio` → reject `< 0.001` as `EmptySketch` or `> 0.75` as `NotASketch` (both HTTP 422) → crop to the stroke bounding box → scale preserving aspect ratio → paste centred on a 512×512 white canvas → return RGB. |
| 3 | **Model** | The normalised sketch is passed to the **same** `CLIPModelWrapper.encode_image()` used for photographs. There is no sketch-specific encoder or fine-tuned sketch model. |
| 4 | **Embedding** | L2-normalised `(512,)` vector in the same space as photo and text embeddings. |
| 5 | **Similarity** | Cosine similarity to catalogue image vectors. |
| 6 | **Vector search** | `search_service.search_sketch()` calls `self.engine.search_by_image(processed, top_k=top_k)` **without** a `datasets` argument, so all loaded indexes are searched. |
| 7 | **Ranking** | `_balance_datasets()` + `_apply_min_score(..., min_similarity_sketch = 0.55)`. No intent or attribute filtering. |
| 8 | **Results** | Pagination runs with server defaults; `query_type` is forced to `"sketch"`; `query_time_ms` is the measured encode+search time. Synthetic-sketch verification completed in roughly **84 ms** in the prior live audit. |
| 9 | **Display** | Identical card grid. Because sketches are out-of-distribution for a photo-trained CLIP model, the floor is lower than image search but the semantic quality is visibly weaker — an honest limitation of using one shared encoder without sketch fine-tuning. |

> **Validation honesty:** sketch validation is statistical, not semantic. It reliably rejects blank pages and solid fills. A photograph whose dark-pixel ratio happens to fall between 0.1% and 75% would pass the check, because there is no sketch-vs-photo classifier in the codebase.

```mermaid
flowchart LR
    A["User sketch upload"] --> B["POST /search/sketch<br/>multipart form"]
    B --> C["size + decode checks<br/>413 / 422"]
    C --> D["preprocess_sketch<br/>grayscale, polarity, binarise"]
    D --> E{"stroke_ratio"}
    E -->|"< 0.001"| X["422 EmptySketch"]
    E -->|"> 0.75"| Y["422 NotASketch"]
    E -->|"valid"| F["crop + resize + centre<br/>512x512 white canvas"]
    F --> G["CLIP image encoder<br/>(shared with photos)"]
    G --> H["L2 normalise 512-D"]
    H --> I["FAISS IndexFlatIP<br/>all datasets"]
    I --> J["balance + floor 0.55"]
    J --> K["paginate + image_url"]
    K --> L["React sketch results"]
```

### 2.D Text + image (multimodal) retrieval

**Entry point:** `HomePage.tsx` multimodal mode → `client.searchMultimodal(file, text, 30, textWeight, page, pageSize)`.

| # | Stage | What actually happens (code-level) |
|---|---|---|
| 1 | **Input** | `POST /search/multimodal` as multipart with `file`, `text` (1–500 chars), `top_k`, `text_weight` (0–1, default 0.5), optional `datasets` (comma-separated), `page`, `page_size`. All are declared as **`Form`**, so unlike image/sketch, pagination and weighting genuinely work here. |
| 2 | **Preprocess** | Image: size + decode validation, no sketch normalisation. Text: used **raw** — no intent detection, no attribute parsing, no query rewriting. This is an asymmetry worth stating: multimodal text gets none of the text-mode query intelligence. |
| 3 | **Model** | Both CLIP encoders run: `encode_text(text)` and `encode_image(image)`. |
| 4 | **Embedding** | `text_emb` and `image_emb` are individually unit-length. Fusion: `fused = text_emb * text_weight + image_emb * (1 - text_weight)`, then `fused /= ||fused||`. With `text_weight=0.5` the result is the normalised mean direction; weights near 1 behave like text search, near 0 like image search. |
| 5 | **Similarity** | Cosine similarity between the fused vector and each indexed image vector. |
| 6 | **Vector search** | `search_service.search_multimodal()` calls `self.engine._search_all(fused, top_k, datasets)` directly and slices `[:top_k]`. It bypasses `search_by_embedding()` (so no double merge), but `_search_all` still merges all selected indexes. |
| 7 | **Ranking** | `_balance_datasets()` + `_apply_min_score(..., min_similarity_multimodal = 0.50)`. No metadata filters. |
| 8 | **Results** | Pagination applies. **`query_time_ms` is hard-coded to `0.0`** in this code path, so the UI cannot show a real latency for multimodal queries. This is a reporting defect, not a retrieval defect. |
| 9 | **Display** | Same grid with the label "Text + image search". The UI does not currently expose the `text_weight` slider in the main search flow, even though the API and client function support it. |

```mermaid
flowchart LR
    A["Image upload +<br/>text prompt"] --> B["POST /search/multimodal<br/>FormData: file, text, text_weight"]
    B --> C["size + decode checks"]
    C --> D["CLIP image encoder"]
    B --> E["raw text (no intent parsing)"]
    E --> F["CLIP text encoder"]
    D --> G["image embedding 512-D"]
    F --> H["text embedding 512-D"]
    G --> I["fused = w*text + (1-w)*image<br/>re-normalise"]
    H --> I
    I --> J["FAISS IndexFlatIP<br/>selected datasets"]
    J --> K["merge + sort cosine"]
    K --> L["balance + floor 0.50"]
    L --> M["paginate + image_url"]
    M --> N["React results<br/>query_time_ms = 0.0"]
```
---

## 3. Proposed solution: problem → solution → implementation → evidence

The table below is the project's solution argument in evaluable form. It does not claim that every idea is finished; the **Status** column is the honest boundary.

| # | Problem in fashion retrieval | Proposed solution | Implementation (file / symbol) | Evidence | Status |
|---|---|---|---|---|---|
| P1 | Users express intent as text, photos, or sketches, but catalogue data is images only | One **shared vision-language embedding space** so all query types become comparable 512-D vectors | `src/models/clip_wrapper.py::CLIPModelWrapper.encode_text/encode_image`; `src/retrieval/search.py::SemanticSearchEngine` | Live text, image, sketch, and multimodal requests all return ranked catalogue items from the same indexes | **Implemented** |
| P2 | Keyword/BM25 search cannot match "looks like this" or paraphrase | **Semantic nearest-neighbour retrieval** with cosine similarity over CLIP embeddings | `src/indexing/faiss_index.py::FAISSIndex.search`; `_search_all()` in `src/retrieval/search.py` | `score_meaning: "cosine_similarity"`, monotonic score ordering in responses | **Implemented** |
| P3 | Encoding 360k images per request is impossible | **Offline embedding generation** with batching, checkpointing, and persisted `.npy` + FAISS files; **in-memory FlatIP** at query time | `src/embeddings/generator.py::generate/generate_incremental`; `scripts/run_embeddings.py`, `generate_fashioniq_embeddings.py`, `run_polyvore_embeddings.py`; `scripts/build_index.py` | 360,438 vectors loaded; `/health` reports three datasets; `benchmark_report.json` text search median **1.8 ms** (30 samples) | **Implemented** |
| P4 | CLIP returns visually similar items of the **wrong category** (e.g. a sandal for "bag") | **Intent-aware candidate filtering** using a curated fashion taxonomy, then **soft attribute filtering** on colour/material/pattern/style/brand | `_TEXT_INTENTS`, `_detect_text_intent`, `_parse_attributes`, `_select_by_attributes` in `backend/app/services/search_service.py` | Live "black casual sneakers" returned **27/27** items with category `Sneakers` | **Implemented** |
| P5 | Nearest-neighbour search always returns *something*, so out-of-catalogue queries look falsely confident | **Absolute relevance floors per mode**, applied after balancing, configurable in one place | `min_similarity_text/intent/attribute/image/sketch/multimodal` in `backend/app/core/config.py`; `_apply_min_score()` | Floors are visible in ranking logic; empty result sets are possible by design | **Implemented** |
| P6 | A 191,961-item corpus can drown the smaller corpora | **Weighted, deterministic balancing** by raw score with optional per-dataset caps, instead of naive concatenation | `_balance_datasets()` (`dataset_weights`, `max_results_per_dataset`) | Responses contain a mix of datasets for general queries; ties resolved by weight | **Implemented** |
| P7 | Visual similarity alone cannot recommend a *compatible* outfit | **Outfit graph + visual hybrid**: Polyvore co-occurrence structure combined with CLIP similarity | `src/retrieval/outfit_graph.py::OutfitGraph`; `recommendation_service.recommend_compatible/score_compatibility/similar_outfits/fill_in_the_blank` | `/recommend`, `/compatibility`, `/similar-outfits`, `/fill-in-the-blank` work; graph has 21,889 outfits and 7,076 compatibility rows | **Implemented (API)**; `/recommend` reachable from UI via deep link, the rest **API-only** |
| P8 | Hand-drawn sketches are out-of-distribution for a photo-trained encoder | **Sketch canonicalisation**: polarity normalisation, binarisation, bbox crop, centred 512×512 canvas | `backend/app/utils/image_utils.py::preprocess_sketch` | Synthetic sketch search returned ranked results in ~84 ms; blank/solid uploads rejected with 422 | **Partial** — no sketch-specific fine-tuning |
| P9 | Retrieval quality is asserted, not measured | Compute **Recall@K, mAP, nDCG** on labelled relevance sets, plus an ablation of filters/floors | No implementation found in `src/`, `scripts/`, `backend/` | Only `scripts/validate.py` (43 functional checks, 42 pass at audit time) and `benchmark_report.json` (latency) exist | **Proposed** |
| P10 | No personalisation or user profiles despite "personalized-ish" framing in the README | Persist query history and learn per-user dataset/attribute preferences | `frontend/src/hooks/useSearch.ts` stores only a 10-item text history in `localStorage` | No profile store, no user IDs, no re-ranking by user | **Proposed** |
| P11 | Flat search will not scale beyond a workstation | Switch to IVF/HNSW/PQ, shard by dataset, add a GPU index | `FAISSIndex.build()` supports `IndexIVFFlat`, `configs/config.yaml` mentions `nprobe`, but deployed indexes are `Flat` | `/health` reports `FlatIP`; `build_index.py`'s IVF string is not what is deployed | **Proposed / Partial** |
| P12 | Operators need visibility into model, index, GPU, and cache state | Health, stats, dataset, embedding-status endpoints plus request monitoring | `routes/health.py`, `routes/datasets.py`, `core/monitoring.py`, `core/middleware.py` | Live `/health` returned GPU name, memory, cache hit-rate, per-dataset counts | **Implemented** |

**One-paragraph defence of the solution:** The core scientific bet is that a pretrained contrastive vision-language model already provides a usable shared space for fashion, so the engineering effort should go into **retrieval discipline** (intent, attributes, floors, balancing, transparent scores) rather than into training a new model. The evidence supports that bet for text, photo, and multimodal search; it is weakest for freehand sketches, which is exactly where the project is honest about needing fine-tuning.

---

## 4. AI/ML architecture and model pipeline

### 4.1 Model choice and representation

| Property | Value | Why it matters |
|---|---|---|
| Architecture | OpenCLIP **ViT-B-32** | 32×32 patch ViT; small enough for a 4 GB laptop GPU, strong zero-shot retrieval |
| Pretraining | `laion2b_s34b_b79k` | LAION-2B contrastive pretraining aligns image and text |
| Embedding size | **512** | Shared by all three indexes and both encoders |
| Image input | 224×224 after `open_clip` preprocessing | Fixed by ViT-B-32 |
| Text context | 77 tokens | Longer prompts are truncated |
| Precision | fp16 when CUDA is available, otherwise fp32 | `use_fp16 and device.type == "cuda"` |
| Normalisation | L2 normalisation after every encode | Makes FAISS inner product equal cosine similarity |
| Fine-tuning | **None** | No fashion-specific training, no sketch training, no learned fusion |

### 4.2 Why a shared space works — and where it doesn't

CLIP is trained contrastively: matching image–text pairs are pulled together, non-matching pairs pushed apart. That is why a text query can retrieve an image without any caption model, and why a photo can retrieve visually similar photos. The same geometry also explains the failure modes:

- **Fashion jargon gap:** "chappal", "jumper", "frock", "bootie", "trainer" are weak or unknown to CLIP; hence `_QUERY_REWRITES`.
- **Category vs. appearance:** CLIP encodes appearance, not taxonomy; hence the explicit intent and attribute filters.
- **Sketch domain gap:** line art is not a photograph; hence canonicalisation, a lower floor, and an explicit "partial" rating.
- **Score calibration:** cosine values are not probabilities. Text→image tops out around 0.20–0.45, photo→photo around 0.75–0.92, which is why each mode has its own floor.

### 4.3 Model and data pipeline

```mermaid
flowchart TB
    subgraph Offline["OFFLINE: build once"]
        D1["DeepFashion2<br/>191,961 images + annos"]
        D2["FashionIQ<br/>74,381 images + captions"]
        D3["Polyvore<br/>94,096 items + outfit graph"]
        M1["preprocess_deepfashion2.py<br/>category, bbox, landmarks"]
        DS["PyTorch Dataset<br/>+ CLIP preprocess"]
        G["EmbeddingGenerator<br/>batch 64, workers 4<br/>checkpoint every 5,000"]
        E1[("deepfashion2 embeddings.npy<br/>191,961 x 512")]
        E2[("fashioniq embeddings.npy<br/>74,381 x 512")]
        E3[("polyvore embeddings.npy<br/>94,096 x 512")]
        B["FAISSIndex.build<br/>normalize_L2 + IndexFlatIP"]
        I[("index.faiss<br/>item_ids.pkl<br/>metadata.pkl")]
        D1 --> M1 --> DS
        D2 --> DS
        D3 --> DS
        DS --> G
        G --> E1 & E2 & E3
        E1 & E2 & E3 --> B --> I
    end

    subgraph Online["ONLINE: per request"]
        Q1["text"] --> T["tokenizer + text encoder"]
        Q2["photo"] --> P["224 preprocess + image encoder"]
        Q3["sketch"] --> S["canonicalise + image encoder"]
        Q4["text + photo"] --> F["w*text + (1-w)*image<br/>re-normalise"]
        T --> V["512-D unit vector"]
        P --> V
        S --> V
        F --> V
        V --> NN["FAISS cosine search<br/>across 3 indexes"]
        NN --> FIL["intent / attribute filters<br/>balance / floor"]
        FIL --> OUT["ranked items + raw cosine"]
    end

    I -.-> NN
```

### 4.4 Worked example: "black casual sneakers"

This traces the verified live request end to end. All numbers below are observed, not hypothetical.

**Step 1 — Parse.** `_detect_text_intent("black casual sneakers")` matches `"sneakers"` (8 chars) in the `sneaker` intent; the generic `shoe` intent does not match because the literal token "shoe" is absent. `_parse_attributes` returns `{color: ("black",), style: ("casual",)}`. `_rewrite_query_for_clip` changes nothing.

**Step 2 — Encode.** The text is tokenised to at most 77 tokens and encoded by ViT-B-32 into one L2-normalised 512-D vector.

**Step 3 — Deep pool.** Because an intent exists, `search_depth = min(max(30×60, 2000), 3000) = 2000`. Each of the three FlatIP indexes is asked for its top 2,000 neighbours; up to 6,000 candidates are merged and sorted by cosine.

**Step 4 — Category filter.** Candidates whose metadata (`category`, `category_group`, `categories`, fallback `text`) do not contain `sneaker(s)`/`trainer(s)` are removed. In practice this leaves Polyvore footwear rows, because DeepFashion2's 13 categories contain no footwear and FashionIQ metadata does not expose those category terms.

**Step 5 — Attribute tier.** `_select_by_attributes` computes per-item coverage of `{black, casual}`. Only a minority of titles contain "casual", so the selector keeps the highest coverage tier that still has at least 3 items. The observed list is uniformly black sneakers; "casual" appears in some titles (e.g. item `123413805_3`, "converse women's chuck taylor star ox casual sneakers finish line") but is not guaranteed in every row because of the minimum-results fallback.

**Step 6 — Floor.** Because intent **and** attributes are present, `min_similarity_text_attribute = 0.24` is used instead of the 0.30 general floor. This is the only reason items in the 0.24–0.28 band survive.

**Step 7 — Rank, cut, paginate.** `_balance_datasets` sorts by raw cosine and cuts to `top_k=30`. **27** items pass the floor. Pagination reports `page=1`, `page_size=30`, `total_pages=1`.

**Step 8 — Observed result set.**

| Rank | item_id | Dataset | Score (cosine) | Metadata text |
|---|---|---|---|---|
| 1 | `132769509_2` | polyvore | 0.29210 | rick owens black white sole adidas edition sneakers |
| 2 | `121770447_3` | polyvore | 0.28934 | sneakers pop black |
| 3 | `170900416_4` | polyvore | 0.27669 | paolo iantorno suede dip dyed ash black high top sneakers |
| 4 | `113656645_4` | polyvore | 0.27151 | sneakers zip black |
| 5 | `113947540_4` | polyvore | 0.26337 | girl women's jumper black white |
| … | … | … | … | … |
| 27 | `123982878_3` | polyvore | 0.24180 | converse chuck taylor star high top optical black canvas shoes |

All rows have `metadata.category = "Sneakers"` and `metadata.image_url = /images/polyvore/{item_id}`. `query_time_ms` was **5148.57 ms** for this cold deep-pool query.

**Step 9 — What the UI shows.** The top card is labelled "100% relative match" because the frontend divides each score by the top score: rank 27 displays ≈ `0.24180 / 0.29210 = 82.8%`. This is **relative ranking**, not a calibrated probability. The raw cosine (`0.2921`) is the scientific number; the percentage is a presentation aid.

**What this example proves and does not prove.** It proves that intent + attribute + floor + balancing cooperate and that the returned items really are black sneakers. It does **not** prove recall against a ground-truth relevance set, because no Recall@K/mAP evaluation exists.
---

## 5. Dataset architecture and processing

### 5.1 Verified corpora

| Dataset | Raw form on disk | Loader / preprocessing | Indexing entry point | Indexed items (verified) | Index dir size | Useful metadata |
|---|---|---|---|---|---|---|
| **DeepFashion2** | `datasets/DeepFashion2/train/image/` (JPEG) + `train/annos/` (one JSON per image) | `scripts/preprocess_deepfashion2.py` → `data/deepfashion2_metadata.json`; `src/datasets/deepfashion2.py::DeepFashion2Dataset` | `scripts/run_embeddings.py` → `src/embeddings/generator.py` → `embeddings/faiss` | **191,961** | ~388 MB | 13 garment categories, category group, bounding box, landmarks, segmentation point count, style, occlusion, item count, pair id |
| **FashionIQ** | `datasets/FashionIQ/fashionIQ_dataset/images/` (PNG) + `captions/cap.*.json` + `image_splits/` | `src/datasets/fashioniq.py::FashionIQDataset`; caption triplets `{target, candidate, captions}` | `scripts/generate_fashioniq_embeddings.py` | **74,381** total; **21,063** carry captions | ~152 MB | image id, captions, categories (`dress`, `shirt`, `toptee`), split |
| **Polyvore** | `datasets/Polyvore/images/` + `polyvore_marqo_metadata.json` + `polyvore.tar.gz` outfit annotations | `src/datasets/polyvore.py::PolyvoreDataset` (skips corrupt images) | `scripts/run_polyvore_embeddings.py` (embeds and builds the index in one pass) | **94,096** | ~191 MB | item id, category string, title/description text, image path |
| **Total** | — | — | — | **360,438** | ~731 MB | — |

All three indexes are **512-D `IndexFlatIP`** on L2-normalised vectors; `/health` reports `faiss_index_type: "FlatIP"` and per-dataset `embedding_dim: 512`.

### 5.2 Outfit-graph layer (Polyvore only)

| Graph fact | Verified value |
|---|---|
| Item IDs referenced by outfits | **142,480** |
| Outfits | **21,889** |
| Compatibility rows | **7,076** |
| Graph item IDs with **no** indexed embedding | **48,384** (≈34%) |

**Consequence (honest limitation):** the structural graph is broader than the visual catalogue. `recommend_compatible()` returns graph peers even when a peer has no FAISS row; visual scoring for such peers falls back to `0.0`, and the UI may receive an item id that has no displayable image. The hybrid score is `0.4 × graph_score + 0.6 × visual_score` when the visual layer is available.

### 5.3 Dataset processing flowchart

```mermaid
flowchart TB
    subgraph RAW["Raw data on disk"]
        R1["DeepFashion2<br/>191,961 JPEG + 191,961 JSON"]
        R2["FashionIQ<br/>74,381 PNG + caption JSON"]
        R3["Polyvore<br/>images + item metadata + outfit tar.gz"]
    end

    subgraph PREP["Preprocessing"]
        P1["preprocess_deepfashion2.py<br/>parse item1/item2, map 13 categories"]
        P2["FashionIQDataset<br/>join images, captions, splits"]
        P3["PolyvoreDataset<br/>title/category, skip corrupt images"]
    end

    subgraph META["Metadata artefacts"]
        M1[("data/deepfashion2_metadata.json")]
        M2[("FashionIQ metadata")]
        M3[("polyvore_marqo_metadata.json")]
        MG[("OutfitGraph<br/>21,889 outfits / 142,480 items")]
    end

    subgraph EMB["Embedding generation - GPU"]
        T["CLIP preprocess 224x224<br/>batch 64, 4 workers"]
        EN["OpenCLIP ViT-B-32<br/>fp16, L2-normalise"]
        S[("*.npy float32<br/>N x 512")]
        ID[("item_ids + metadata<br/>aligned by row")]
    end

    subgraph IDX["Index build"]
        N["faiss.normalize_L2"]
        F["IndexFlatIP.add"]
        OUT[("index.faiss<br/>item_ids.pkl<br/>metadata.pkl<br/>index_info.json")]
    end

    subgraph SERVE["Startup load"]
        L["SemanticSearchEngine.load_indices<br/>one FAISSIndex per dataset"]
    end

    R1 --> P1 --> M1
    R2 --> P2 --> M2
    R3 --> P3 --> M3
    R3 --> MG
    M1 & M2 & M3 --> T --> EN --> S
    EN --> ID
    S & ID --> N --> F --> OUT --> L
    MG --> L
```

**Processing guarantees and gaps**

- Embedding rows and `item_ids`/`metadata` are appended in the same order during generation, which is what makes `FAISSIndex.search()` able to map a FAISS ordinal back to a stable item id.
- `EmbeddingGenerator.generate_incremental()` checkpoints every 5,000 images (`configs/config.yaml: embedding.checkpoint_every`), so an interrupted 191k run can resume instead of restarting.
- DeepFashion2's validation split is **not** indexed; only `train/` is used. There is therefore no held-out retrieval evaluation set in the running system.
- FashionIQ captions are stored as metadata but **do not form a separate searchable text corpus**. Text search queries the shared CLIP space; it does not perform caption matching or BM25.
- Polyvore image loading skips corrupt files. That is why the indexed count (94,096) is the authoritative number, not the raw directory count.

### 5.4 Why three corpora instead of one

| Corpus | Contribution to the system |
|---|---|
| DeepFashion2 | Scale and fine-grained garment categories with annotations; dominates raw vector count. |
| FashionIQ | Relative captions and category diversity; useful for attribute words in metadata. |
| Polyvore | The only corpus with footwear/bags/accessories **and** outfit co-occurrence structure, so it powers intent queries such as "sneakers" and the recommendation layer. |

This explains the verified "black casual sneakers" result set being entirely Polyvore: the filters are doing exactly what the data supports, not what a demo would prefer.
---

## 6. Frontend ↔ backend communication

### 6.1 Transport, base URL, and proxying

| Concern | Implementation |
|---|---|
| Base URL | `frontend/src/api/types.ts::getApiBase()`: `VITE_API_BASE_URL` if set → otherwise `http://127.0.0.1:8001` when `window.location.hostname === "127.0.0.1"` → otherwise the relative prefix `/api`. |
| Dev proxy | `frontend/vite.config.ts`: `/api` → `http://127.0.0.1:8001` **with the `/api` prefix stripped**; `/images` → same target **without** rewriting. Frontend port `5174`, backend port `8001`. |
| CORS | Explicit allow-list in `backend/app/core/config.py`: `localhost:5173`, `127.0.0.1:5173`, `localhost:5174`, `127.0.0.1:5174`, plus a placeholder production origin. No wildcard because `allow_credentials=True`. |
| Timeouts | Metadata calls `20,000 ms`; all searches `SEARCH_TIMEOUT_MS = 120,000 ms`. A timeout raises `ApiTimeoutError` with an operator-facing message. |
| Payload types | JSON for `/search/text`, `/similar`, `/recommend`; `multipart/form-data` for `/search/image`, `/search/sketch`, `/search/multimodal`; JSON array for `/search/embedding`. |
| Image URLs | Backend injects `metadata.image_url = /images/{dataset}/{item_id}`. Cards prefer that value and fall back to `getImageUrl()` → `/api/images/{dataset}/{item_id}`. Both resolve through the Vite proxy in dev. Calling `/api/images/...` **directly** on port 8001 returns 404 because the backend route is `/images/...`. |

### 6.2 Endpoint contract map

| Method | Path | Parameter location | Consumed by UI | Notes |
|---|---|---|---|---|
| POST | `/search/text` | JSON body: `text`, `top_k`, `datasets`, `page`, `page_size` | Yes | Requires `text`, **not** `query` |
| POST | `/search/image` | multipart `file`; `top_k/page/page_size` declared **Query** | Yes | UI sends them as form → ignored (**Defect**) |
| POST | `/search/sketch` | multipart `file`; `top_k/page/page_size` declared **Query** | Yes | Same defect as image |
| POST | `/search/multimodal` | multipart `file`, `text`, `top_k`, `text_weight`, `datasets`, `page`, `page_size` | Yes | All `Form`, so pagination works |
| POST | `/search/embedding` | JSON array of 512 floats | No | **API-only**; validates dimension and finiteness |
| POST | `/similar` | JSON: `item_id`, `dataset`, `top_k`, `page`, `page_size` | Yes (deep link) | Excludes the seed item |
| POST | `/recommend` | JSON: `item_id`, `dataset`, `top_k`, `category` | Yes (deep link) | Graph + visual hybrid, no pagination fields |
| POST | `/outfit/similar` | JSON outfit request | No | **API-only** |
| POST | `/outfit/compatibility` | JSON item list | No | **API-only** |
| POST | `/outfit/fill-in-the-blank` | JSON question/answers | No | **API-only** |
| GET | `/images/{dataset}/{item_id:path}` | path | Yes | Serves dataset files with path-traversal guards |
| GET | `/health` | — | Stats page | GPU, cache, dataset stats |
| GET | `/stats` | — | Stats page | Totals, index type, embedding dim |
| GET | `/datasets` | — | Yes (dataset filter) | Returns name/items/index size/loaded flag |
| GET | `/embedding-status` | — | No | **API-only**; checks `.npy` existence/shape |
| GET | `/cache-stats` | — | Stats page | LRU size/hits/misses/hit-rate |
| POST | `/upload` | multipart `file` | No | Saves to `data/uploads`, returns UUID; search endpoints do not require it |

### 6.3 Real request/response examples

#### (a) Text search — verified live

```http
POST http://127.0.0.1:8001/search/text
Content-Type: application/json

{"text":"black casual sneakers","top_k":30,"datasets":null,"page":1,"page_size":30}
```

```json
{
  "items": [
    {
      "item_id": "132769509_2",
      "score": 0.292102187871933,
      "dataset": "polyvore",
      "metadata": {
        "category": "Sneakers",
        "text": "rick owens black white sole adidas edition sneakers",
        "image_url": "/images/polyvore/132769509_2"
      }
    },
    {
      "item_id": "121770447_3",
      "score": 0.28934383392333984,
      "dataset": "polyvore",
      "metadata": {
        "category": "Sneakers",
        "text": "sneakers pop black",
        "image_url": "/images/polyvore/121770447_3"
      }
    }
  ],
  "pagination": {"page": 1, "page_size": 30, "total_results": 27, "total_pages": 1, "has_next": false, "has_previous": false},
  "query_time_ms": 5148.572793000312,
  "query_type": "text",
  "total_results": 27,
  "score_meaning": "cosine_similarity"
}
```

(Only 2 of 27 items are shown; the remaining 25 are the same shape.)

#### (b) Image search — verified live, and proof of the pagination defect

Command actually executed inside the WSL distro:

```bash
curl -X POST 'http://127.0.0.1:8001/search/image' \
  -F 'file=@datasets/DeepFashion2/train/image/000001.jpg' \
  -F 'top_k=3' -F 'page=1' -F 'page_size=3'
```

```json
{
  "items": [
    {"item_id":"000001","score":0.9999977350234985,"dataset":"deepfashion2",
     "metadata":{"category":"short sleeve top","category_id":1,"category_group":"top",
                 "image_path":"train/image/000001.jpg","image_url":"/images/deepfashion2/000001"}},
    {"item_id":"059560","score":0.7300637364387512,"dataset":"deepfashion2",
     "metadata":{"category":"short sleeve top","category_id":1,"category_group":"top",
                 "image_path":"train/image/059560.jpg","image_url":"/images/deepfashion2/059560"}},
    {"item_id":"059562","score":0.7228986024856567,"dataset":"deepfashion2",
     "metadata":{"category":"short sleeve top","category_id":1,"category_group":"top",
                 "image_path":"train/image/059562.jpg","image_url":"/images/deepfashion2/059562"}}
  ],
  "pagination": {"page":1,"page_size":30,"total_results":3,"total_pages":1,
                 "has_next":false,"has_previous":false},
  "query_time_ms": 154.61094100010087,
  "query_type": "image",
  "total_results": 3,
  "score_meaning": "cosine_similarity"
}
```

**What this response proves:**

1. Sending `page_size=3` as a **form field** did nothing: `pagination.page_size` is still `30`. The parameters are `Query` parameters in `routes/search.py`, so only query-string values work.
2. Photo→photo self-retrieval is essentially exact (`0.9999977`), which confirms deterministic preprocessing and normalisation.
3. The `0.70` image floor is active: only 3 of the top-30 candidates cleared it.
4. The metadata route works: `item_id` `000001` maps to `train/image/000001.jpg` and a matching servable URL.

#### (c) Sketch search — request and exact response shape

```bash
curl -X POST 'http://127.0.0.1:8001/search/sketch' -F 'file=@sketch.png'
```

```json
{
  "items": [
    {"item_id": "…", "score": 0.68, "dataset": "polyvore",
     "metadata": {"category": "…", "image_url": "/images/polyvore/…"}}
  ],
  "pagination": {"page": 1, "page_size": 30, "total_results": 12, "total_pages": 1,
                 "has_next": false, "has_previous": false},
  "query_time_ms": 84.0,
  "query_type": "sketch",
  "total_results": 12,
  "score_meaning": "cosine_similarity"
}
```

Values in this block are illustrative of the verified shape and the observed ~84 ms synthetic-sketch run; only text and image bodies above are verbatim captures. Empty or solid uploads instead return HTTP 422 with `{"reason":"EmptySketch"}` or `{"reason":"NotASketch"}`.

#### (d) Multimodal search

```bash
curl -X POST 'http://127.0.0.1:8001/search/multimodal' \
  -F 'file=@photo.jpg' -F 'text=black leather jacket' \
  -F 'top_k=30' -F 'text_weight=0.5' -F 'page=1' -F 'page_size=30'
```

Response uses the same `SearchResponse` schema with `"query_type": "multimodal"` and **`"query_time_ms": 0.0`** (hard-coded). Fusion is `w·text + (1-w)·image`, re-normalised, then cosine search with a `0.50` floor.

#### (e) Similar items and recommendations

```json
// POST /similar
{"item_id":"000001","dataset":"deepfashion2","top_k":10,"page":1,"page_size":30}
// POST /recommend
{"item_id":"132769509_2","dataset":"polyvore","top_k":10,"category":null}
```

`/similar` returns `SearchResponse` without the seed item. `/recommend` returns graph peers enriched with `visual_score` and `hybrid_score`; it also reports `query_time_ms: 0.0`.

### 6.4 Sequence diagram (text search, with cache and image display)

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant R as React (HomePage/useSearch)
    participant C as client.ts
    participant A as FastAPI route /search/text
    participant S as SearchService
    participant K as ResponseCache
    participant E as SemanticSearchEngine
    participant M as CLIPModelWrapper
    participant F as FAISSIndex x3
    participant I as /images route

    U->>R: type text + press search
    R->>C: searchText(text, 30, datasets, page, page_size)
    C->>A: POST /search/text (JSON)
    A->>S: search_text(...)
    S->>S: _parse_text_query (intent, attributes, rewrite)
    S->>K: get(make_key("text", ...))
    alt cache hit
        K-->>S: items + total + query_type
        S-->>A: page slice, query_time_ms = 0.0
    else cache miss
        S->>E: search_by_text(plan.clip_text, depth)
        E->>M: encode_text()
        M-->>E: 512-D unit vector
        E->>F: search(query, k)
        F-->>E: ids, scores, metadata
        E-->>S: merged + sorted hits
        S->>S: category filter, attribute tier,<br/>balance, floor, paginate
        S->>K: set(key, items)
        S-->>A: SearchResponse dict
    end
    A-->>C: SearchResponse JSON
    C-->>R: items + pagination
    R->>U: render cards (rank, cosine, dataset badge)
    U->>I: GET /images/{dataset}/{item_id} (via Vite proxy)
    I-->>U: image bytes (200) or 404 JSON
```

### 6.5 Error contract and frontend behaviour

| Condition | Backend result | Frontend result |
|---|---|---|
| Upload > 10 MB | HTTP 413 `FileTooLarge` with size and limit | Search fails with `API 413: …` |
| Empty/corrupt upload | HTTP 422 `EmptyFile` / image decode reason | Search fails with `API 422: …` |
| Blank or solid sketch | HTTP 422 `EmptySketch` / `NotASketch` + `stroke_ratio` | Search fails with the same message |
| Unknown image id / traversal attempt | 404 / 403 from `routes/images.py` | Card shows the `ImageOff` fallback icon |
| No item above the floor | 200 with `items: []` and `total_results: 0` | "No results" empty state, not fabricated neighbours |
| Request exceeds 120 s | No response within timeout | `ApiTimeoutError` advising to check the backend and index |
| Bad embedding dimension | 422 `BadDimension` with expected/received | API-only path, surfaced as an error string |
---

## 7. Implementation status: what is real, what is partial, what is planned

| Component | Implementation | Status | Source file | Pending work |
|---|---|---|---|---|
| OpenCLIP model load + fp16 | `CLIPModelWrapper` with automatic CUDA/CPU selection | **Implemented** | `src/models/clip_wrapper.py` | Optional fashion/sketch fine-tuning |
| Text→image retrieval | Intent + attribute + floor + deep pool | **Implemented** | `backend/app/services/search_service.py`, `src/retrieval/search.py` | Learned re-ranker; evaluation metrics |
| Photo→image retrieval | Upload validation + CLIP encode + FAISS | **Implemented** | `backend/app/api/routes/search.py`, `src/retrieval/search.py` | Fix ignored pagination params |
| Sketch→image retrieval | Canonicalisation + shared encoder | **Partial** | `backend/app/utils/image_utils.py::preprocess_sketch` | Sketch-specific training; semantic sketch-vs-photo check |
| Text+image retrieval | Weighted embedding fusion | **Implemented** | `search_service.search_multimodal()` | Expose weight slider; fix `query_time_ms` |
| Intent detection | 19 curated fashion intents, longest-term match | **Implemented** | `_TEXT_INTENTS`, `_detect_text_intent` | Learn intents from data; multilingual terms |
| Attribute filtering | 5 groups, tiered coverage, min-3 fallback | **Implemented** | `_ATTRIBUTE_TERMS`, `_select_by_attributes` | Attribute extraction from image metadata; DeepFashion2 colours |
| Relevance floors | Six per-mode thresholds | **Implemented** | `backend/app/core/config.py` | Calibrate per corpus; evaluate precision/recall trade-off |
| Multi-dataset balancing | Raw-score sort + optional per-dataset cap | **Implemented** | `_balance_datasets()` | Tune weights; expose in UI |
| Response cache | LRU + TTL, text search only | **Partial** | `backend/app/services/cache_service.py` | Cache image/sketch by content hash; Redis for multi-worker |
| Pagination | Slicing + metadata, correct for text/multimodal | **Partial / Defect** | `search_service._build_pagination`; `routes/search.py` | Image/sketch: read `Form` or send query string |
| FAISS build/save/load | FlatIP and IVF support, metadata persistence | **Implemented** | `src/indexing/faiss_index.py` | Switch deployed index to IVF/HNSW at scale |
| Embedding generation | Batched, checkpointed, resumable | **Implemented** | `src/embeddings/generator.py` | Multi-GPU; sharded writing |
| Similar items | Seed embedding lookup, excludes seed | **Implemented** | `search_service.similar_items()` | Use metadata-based re-ranking |
| Outfit recommendation | Polyvore graph + visual hybrid | **Implemented** | `recommendation_service.recommend_compatible()` | Filter unindexed graph peers |
| Fill-in-the-blank | Mean-embedding ranking of answers | **API-only** | `recommendation_service.fill_in_the_blank()`, `/outfit/fill-in-the-blank` | UI, evaluation protocol |
| Compatibility scoring | Graph co-occurrence + visual coherence | **API-only** | `score_compatibility()`, `/outfit/compatibility` | UI, calibrated thresholds |
| Similar outfits | Jaccard + mean-embedding similarity | **API-only** | `similar_outfits()`, `/outfit/similar` | UI, dataset labels for evaluation |
| Search UI | Four modes, history, grid, preview | **Implemented** | `frontend/src/pages/HomePage.tsx`, `hooks/useSearch.ts`, `components/*` | Multimodal weight control; URL-synced mode |
| Deep links | `?similar=`, `?dataset=`, `?recommend=` | **Implemented** | `HomePage.tsx` | Shareable search state for all modes |
| Stats page | Health, totals, cache | **Implemented** | `frontend/src/pages/StatsPage.tsx` | Historical charts |
| Image serving | Dataset roots, extension fallback, traversal guard | **Implemented** | `backend/app/api/routes/images.py` | CDN / signed URLs in production |
| Upload endpoint | Size + decode validation, UUID storage | **API-only** | `backend/app/api/routes/upload.py` | Connect to a user-visible flow or remove |
| Monitoring | Request timing, GPU stats, slow-request log | **Implemented** | `backend/app/core/monitoring.py`, `middleware.py` | Prometheus export |
| Functional validation | `scripts/validate.py` | **Partial** | `scripts/validate.py` | 42/43 pass; DF2 `"summer shoes"` returns no items |
| Automated tests | No backend `pytest` suite; frontend e2e scaffolding exists | **Partial** | `frontend/e2e/`, project root | Backend unit/integration tests, CI |
| Retrieval metrics | None | **Proposed** | — | Recall@K, mAP, nDCG, ablation of intent/attributes/floors |
| Personalisation | Browser history only | **Proposed** | `frontend/src/hooks/useSearch.ts` | Profiles, preference-aware re-ranking |
| Auth / rate limiting | None | **Proposed** | — | API keys/OAuth, per-client quotas |
| Packaging | Manual Python + npm setup | **Proposed** | — | Docker Compose, lockfiles, CI |
| Dependency completeness | `pydantic-settings` imported but absent from `requirements.txt` | **Defect** | `backend/app/core/config.py`; `requirements.txt` | Add pinned dependency |
| Documentation accuracy | README overstates some capabilities | **Partial** | `README.md` | Align claims with this status table |

---

## 8. Evaluation material

### 8.1 Two-minute architecture walkthrough (spoken script)

> This project is a three-tier cross-modal fashion retrieval system. Offline, a Python pipeline reads three public fashion corpora — DeepFashion2, FashionIQ, and Polyvore — and produces 512-dimensional CLIP embeddings for 360,438 items. Those vectors are L2-normalised and inserted into three FAISS FlatIP indexes, which makes inner product equal cosine similarity. The indexes, item ids, and metadata are persisted to disk.
>
> At runtime, a FastAPI backend loads the OpenCLIP ViT-B-32 model and all three indexes into one process. The React frontend sends a text query, a photo, a sketch, or a photo plus text. The backend encodes the query with the same CLIP model, searches every selected index, merges the hits, and sorts by raw cosine.
>
> The important part is the retrieval discipline after the vector search. For text, a curated intent detector identifies the requested item type, an attribute parser extracts colour, material, pattern, style, and brand, and candidates are filtered against catalogue metadata before balancing. A per-mode absolute floor then removes weak matches, so the system can return an empty list instead of confident nonsense. The response carries the raw cosine, the dataset, the metadata, and image URLs. The frontend renders a ranked grid, and a stats page exposes GPU, index, and cache health.
>
> The architecture is deliberately simple: one model, one embedding space, three flat indexes, one API process. That makes it reproducible and fast on a single laptop GPU, while leaving clear upgrade points for approximate indexes, learned re-ranking, and sketch fine-tuning.

### 8.2 Three-minute methodology (spoken script)

> The methodology has four parts: representation, indexing, query planning, and honest evaluation.
>
> **Representation.** I use OpenCLIP ViT-B-32 pretrained on LAION-2B. It maps images and text into the same 512-dimensional space, so a text description and a photograph become comparable vectors without training a captioner. Every vector is L2-normalised at encode time. No fine-tuning is applied, which keeps the pipeline reproducible and makes the domain gaps explicit rather than hidden.
>
> **Indexing.** Each corpus is embedded offline in batches of 64 with four workers, checkpointed every 5,000 images so a long run can resume. The embeddings, item ids, and metadata are aligned row by row. FAISS then builds an IndexFlatIP, which performs exact inner-product search; on unit vectors this is cosine similarity. DeepFashion2 contributes 191,961 vectors, FashionIQ 74,381, and Polyvore 94,096. Polyvore additionally contributes an outfit graph with 21,889 outfits.
>
> **Query planning.** A query is not sent to FAISS raw. For text, I detect the most specific fashion category using word-boundary matching over a curated vocabulary, extract attributes, and rewrite terms CLIP handles poorly, such as "chappal" to "sandal". If an intent is present, the system retrieves a deeper pool — up to 2,000 neighbours per index — so the metadata filter has enough candidates. Category filtering removes visually similar but semantically wrong items. Attribute filtering is tiered and backs off when fewer than three matches exist, to avoid over-filtering sparse catalogues. Finally, a mode-specific floor is applied: 0.30 for general text, 0.28 for intent-only, 0.24 for intent plus verified attributes, 0.70 for photo queries, 0.55 for sketches, and 0.50 for multimodal.
>
> **Verification.** I verified the running system rather than trusting the README. A live query for "black casual sneakers" returned 27 items, all category Sneakers, scores from 0.2921 to 0.2418, which shows the intent, attribute, and floor stages cooperating. A photo query returned an exact self-match at 0.99999 and two neighbours above the 0.70 floor. Functional validation passes 42 of 43 checks; the one failure is a DeepFashion2 query with no matching footwear category. Latency benchmarking reports a 1.8 ms median for cached text search, while a cold deep-pool query took about 5.1 seconds.
>
> The limitation is evaluation. I have functional validation and latency, but not Recall@K, mAP, or nDCG against labelled relevance judgements. That is the next methodological step, together with ablating the filters to measure exactly how much each stage contributes.

### 8.3 Two-minute proposed-solution pitch (spoken script)

> The problem is that fashion search is inherently multi-modal. A shopper may type "black casual sneakers", upload a photo of a jacket, or sketch a dress, but catalogue systems usually support only keywords. Keyword search also fails on appearance: it cannot answer "find something that looks like this". And a naive vector search introduces a new problem — it always returns nearest neighbours, even when nothing relevant exists, which produces false confidence.
>
> The proposed solution is a shared vision-language embedding space plus retrieval discipline. CLIP provides the shared space: text, photos, and sketches all become 512-dimensional unit vectors. FAISS provides exact cosine search across 360,438 items. On top of that, I add four controls that a plain vector search lacks. First, intent detection restricts results to the requested fashion category. Second, attribute filtering prefers items whose metadata actually contains the requested colour, material, pattern, style, or brand. Third, per-mode relevance floors make "no match" a legitimate answer. Fourth, weighted dataset balancing prevents the largest corpus from monopolising results.
>
> For outfit intelligence, I add a structural layer: a Polyvore co-occurrence graph combined with visual similarity, so recommendations reflect what is worn together, not just what looks alike.
>
> The evidence is concrete. The live "black casual sneakers" query returned 27 of 27 items in the Sneakers category, with raw cosine scores from 0.2921 to 0.2418. The deployed indexes contain 360,438 vectors across three corpora. The system runs end to end on a 4 GB laptop GPU, with the model and indexes loaded in-process and a cache for repeated text queries.
>
> What is proposed versus implemented matters. Implemented: all four search modes, intent and attribute filtering, floors, balancing, caching, similar items, outfit recommendations, image serving, and monitoring. Partial: sketch search, because it reuses a photo-trained encoder without sketch fine-tuning, and pagination for image and sketch endpoints, which currently ignores client page parameters. Proposed: Recall@K and mAP evaluation, personalisation, authentication, containerised deployment, and a switch to approximate indexes at larger scale. I would rather present those boundaries accurately than claim a finished system.
### 8.4 Every diagram in plain language

| Diagram | Plain-language explanation for a non-specialist examiner |
|---|---|
| **§1.4 Full architecture** | Think of four boxes: the browser, the API server, the retrieval library, and the disk. The browser asks the API a question. The API turns the question into a vector using CLIP, asks the three FAISS indexes on disk which catalogue vectors are closest, filters and ranks the answers, and sends them back for the browser to draw as cards. The dotted offline branch is how the indexes were built before any user arrived. |
| **§2.A Text workflow** | The typed sentence is first parsed into a fashion category and attributes. The cleaned sentence becomes a vector, the vector is compared with every catalogue vector, and the resulting candidates are filtered by category and attributes, trimmed by a minimum score, paginated, and drawn. |
| **§2.B Image workflow** | The uploaded photo is checked, decoded, resized to 224×224, and turned into a vector. That vector is compared with catalogue photos; only very close matches above 0.70 survive. The diagram also shows that the client's page settings are currently dropped before they reach the server. |
| **§2.C Sketch workflow** | A sketch is not a photo, so it is first cleaned: grey, black strokes on white, cropped, centred on a square canvas. Then the same photo encoder embeds it. The results are weaker than photo search because the encoder never learned line drawings, which is why the floor is lower and the feature is marked partial. |
| **§2.D Multimodal workflow** | Two encoders run at once: one for the text, one for the image. Their two vectors are blended like mixing two colours, re-normalised, and used as a single query. The blend weight decides whether the result leans toward the words or toward the picture. |
| **§4.3 Model/data pipeline** | The top half is the factory: datasets go in, images are resized and encoded in batches, and three sets of vectors plus three FAISS indexes come out. The bottom half is the shop: a query of any type becomes a vector, is compared against the factory's indexes, filtered, and returned. The dotted arrow shows that the shop only reads what the factory already built. |
| **§5.3 Dataset flowchart** | Three raw corpora are converted into clean metadata, then into vectors, then into indexes. Polyvore additionally produces the outfit graph. Counts on the diagram are the verified indexed counts, not the number of files downloaded. |
| **§6.4 Sequence diagram** | This is a timeline of one text search. The browser calls the API, the API checks the cache first, and on a miss it encodes the query, queries all three indexes, filters and paginates, stores the result, and replies. The last step is the browser fetching the actual product image from the image route. |

### 8.5 Twenty faculty questions and defensible answers

**Q1. What problem does this project solve?**
It lets a user retrieve fashion products using text, a photo, a sketch, or a photo plus text, against a 360k-item multi-corpus catalogue, with transparent similarity scores and controlled false positives.

**Q2. Why use CLIP instead of training a fashion model?**
CLIP already aligns images and text through contrastive pretraining, so it gives a working shared space without a labelled fashion triplet dataset. That keeps the project reproducible on one GPU. Fine-tuning is a future improvement, not a hidden dependency.

**Q3. Explain the shared embedding space simply.**
Every input becomes a point in a 512-dimensional space. Points that mean similar things are close; cosine similarity measures the angle between them. Text, photos, and sketches all land in the same space, so they can be compared directly.

**Q4. Why ViT-B-32 and 512 dimensions?**
ViT-B-32 fits a 4 GB laptop GPU, keeps 360k vectors practical, and natively outputs 512 dimensions. A larger ViT would likely improve accuracy but increase memory and latency; 512 is the model's output size, not an arbitrary compression.

**Q5. How does FAISS retrieve results?**
`IndexFlatIP` computes the inner product between the query and every indexed vector and returns the top-k. It is exact brute-force search. At 360k vectors this is fast enough; at millions, an approximate index such as IVF or HNSW would be needed.

**Q6. Why is inner product the same as cosine similarity?**
Because every vector is L2-normalised to unit length. For unit vectors, the dot product equals the cosine of the angle between them, so FAISS inner product directly yields cosine similarity in `[-1, 1]`.

**Q7. Walk through what happens to a text query.**
Parse intent and attributes, optionally rewrite CLIP-weak words, encode to 512-D, retrieve a deep candidate pool if an intent exists, filter by category, apply the attribute tier, balance and apply the floor, paginate, inject image URLs, and return raw cosine scores.

**Q8. What if the catalogue lacks colour metadata, as in DeepFashion2?**
Attribute filtering is deliberately soft. It scores items by how many requested attributes appear in titles, captions, or category text, keeps the best tier only if at least three items match, and otherwise falls back to the category matches. It never invents colour metadata.

**Q9. How were the relevance floors chosen?**
From observed live score distributions documented in `backend/app/core/config.py`: text roughly 0.30–0.34, image 0.75–0.92, sketch 0.64–0.78, multimodal 0.61–0.77. They are engineering thresholds, not statistically calibrated probabilities; formal calibration is future work.

**Q10. Why is a good text score only about 0.29 while an image score can be 0.99?**
Text→image alignment is inherently weaker than photo→photo matching, and extra query words dilute the text vector. Photo self-retrieval is almost exact because it is essentially the same vector. That is exactly why each mode has its own floor rather than one global threshold.

**Q11. Does the percentage shown in the UI mean accuracy?**
No. It is the item's score divided by the top score for that query, so the first result always shows 100%. The scientific value is the raw cosine, which the API exposes as `score_meaning: "cosine_similarity"`.

**Q12. How does multimodal fusion work?**
The text and image embeddings are combined as `w·text + (1−w)·image` and re-normalised. With `w=0.5` it is the normalised mean. It is a fixed linear fusion, not a learned model, and the UI does not yet expose the weight control.

**Q13. Why is sketch search weaker, and is it really implemented?**
It is implemented and works end-to-end: canonicalisation, encoding, FAISS search, and a 0.55 floor. It is weaker because CLIP was trained on photographs, not line art, and there is no sketch fine-tuning. I mark it partial rather than overselling it.

**Q14. How does outfit recommendation work?**
It combines a Polyvore co-occurrence graph with CLIP visual similarity. For compatible items, the score is `0.4 × graph score + 0.6 × visual score`. The graph covers 142,480 items while only 94,096 are indexed, so about 34% of graph peers have no visual embedding — a known coverage limitation.

**Q15. How do you stop one dataset from dominating?**
All hits are merged and sorted by raw cosine. Dataset weights only break exact ties, and an optional per-dataset cap provides round-robin filling. The default cap is zero, meaning no cap, so balancing is currently score-first rather than quota-first.

**Q16. What is cached, and how much does it help?**
Only text search responses, in a thread-safe LRU cache of 512 entries with a 300-second TTL. The key includes the query text, `top_k`, and dataset selection; pagination is applied after retrieval, so page changes reuse the same entry. The live audit observed a 0.747 hit rate, and cached responses report `query_time_ms: 0.0`.

**Q17. How did you validate correctness and performance?**
Three ways: `scripts/validate.py` functional checks (42 of 43 passed), `benchmark_report.json` latency measurements (text search median 1.8 ms across 30 samples), and live end-to-end requests for every mode. The one functional failure was a DeepFashion2 query for "summer shoes", which is consistent with DeepFashion2 having no footwear category.

**Q18. What are the known defects and limitations?**
Image and sketch endpoints declare pagination as query parameters while the frontend sends form fields, so their pagination is ignored. Multimodal and recommendation paths hard-code `query_time_ms` to 0.0. There is no Recall@K/mAP evaluation, no fine-tuning, no backend test suite, no CI or Docker, and `pydantic-settings` is missing from `requirements.txt`.

**Q19. Is the system really "autonomous"?**
Not in the agentic sense. There is no planner, no self-directed loop, and no tool-using agent. "Autonomous" in the title refers to automatic cross-modal retrieval: the user supplies a query and the system handles encoding, search, filtering, and ranking without manual steps. I would not claim more than that.

**Q20. How would you scale this to millions of items or production traffic?**
Replace FlatIP with IVF/HNSW/PQ, shard indexes by corpus or category, optionally use GPU FAISS, move the cache to Redis, run multiple API workers, serve images from a CDN, and add authentication and rate limiting. The current design is a correct single-node baseline with those upgrade points left explicit.

### 8.6 Implemented vs partial vs proposed — one-page checklist

**Fully implemented and exercised**

- OpenCLIP ViT-B-32 loading, fp16 inference, image and text encoding, L2 normalisation.
- Offline embedding generation with checkpointing; three FAISS FlatIP indexes with 360,438 vectors total.
- Text, photo, and multimodal search end to end; sketch search end to end with statistical validation.
- Intent detection, query rewriting, attribute extraction and tiered filtering.
- Per-mode relevance floors, score-first balancing, pagination for text/multimodal.
- In-process LRU/TTL cache for text queries; image URL injection and image serving.
- Similar items, outfit recommendations, compatibility, FITB, and similar-outfits endpoints.
- React UI with four search modes, history, result grid, preview modal, stats page.
- Health, stats, datasets, embedding-status, cache-stats, and monitoring.

**Partial or defective**

- Sketch quality: shared photo encoder, no sketch fine-tuning; validation is statistical only.
- Image/sketch pagination: client form fields ignored because the route expects query parameters.
- Multimodal and recommendation latency reporting: hard-coded `0.0`.
- Polyvore graph coverage: 48,384 graph items (≈34%) are not in the visual index.
- Validation coverage: 42/43 functional checks; one known DeepFashion2 empty-result case.
- Documentation: README claims exceed what the code supports.
- Dependencies: `pydantic-settings` is imported but not listed in `requirements.txt`.

**API-only (backend works, no frontend surface)**

- `/search/embedding`, `/upload`, `/outfit/similar`, `/outfit/compatibility`, `/outfit/fill-in-the-blank`, `/embedding-status`.

**Proposed, not implemented**

- Recall@K, mAP, nDCG evaluation and filter ablation.
- Fashion-specific or sketch-specific fine-tuning; learned multimodal fusion.
- Personalisation and user profiles; authentication and rate limiting.
- Approximate indexes, sharding, Redis, Docker/CI, and production observability.

**Evidence caveats for the examiner**

- All retrieval metrics reported here are latency or functional outcomes. No ground-truth relevance set was used, so no accuracy claim is made.
- The single "black casual sneakers" example is illustrative of the pipeline, not a benchmark.
- Scores are raw cosine similarities; the UI percentage is relative ranking.
- The audit was read-only; no application file was modified.

---

*End of document. Prepared from direct source inspection plus read-only live verification of the running backend and frontend. Where a feature is incomplete, the limitation is stated in place rather than deferred to a footnote.*
