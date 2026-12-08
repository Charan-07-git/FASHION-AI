"""Search service — wraps SemanticSearchEngine with caching, pagination, image URLs, and balanced ranking."""
from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.retrieval.search import SemanticSearchEngine as _SearchEngine
from src.retrieval.search import SearchResultItem as _ResultItem

from app.core.config import settings
from app.utils.image_utils import preprocess_sketch

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
# Score calibration — FAISS FlatIP on L2-normalised 512-dim vectors
# ═══════════════════════════════════════════════════════════════════
# FAISS IndexFlatIP with normalised embeddings produces cosine similarity
# scores in [-1, 1].  For text→image with CLIP, typical top-20 scores
# are 0.20–0.45.  For image→image, typical scores are 0.55–0.90.
# We expose the raw cosine similarity as the canonical score; the frontend
# can format it as a decimal (0.31) or scale to a % of maximum observed
# similarity for the dataset.
SCORE_MEANING = "cosine_similarity"

# ── Text query intent ─────────────────────────────────────────────────────
# CLIP retrieves nearest visual neighbours, not guaranteed category matches.
# A query like "bag" can otherwise surface a visually similar sandal because
# the untyped result list is dominated by shoes. When the query names an
# obvious fashion category, restrict candidates to metadata categories for
# that item type before balancing/flooring. This is query-time filtering only;
# embeddings and FAISS indexes are untouched.
@dataclass(frozen=True)
class _TextIntent:
    """A recognised fashion item type and the metadata terms that satisfy it."""

    key: str
    query_terms: tuple[str, ...]
    category_terms: tuple[str, ...]


@dataclass(frozen=True)
class _TextQueryPlan:
    intent: str | None
    category_terms: tuple[str, ...]
    attributes: dict[str, tuple[str, ...]]
    clip_text: str


# Specific item types precede generic ones. When several terms match, the
# longest (most specific) term wins; this order only breaks exact-length ties.
_TEXT_INTENTS: tuple[_TextIntent, ...] = (
    _TextIntent(
        "t-shirt",
        (
            "t-shirt", "t-shirts", "t shirt", "t shirts", "tshirt", "tshirts",
            "tee", "tees",
        ),
        ("t-shirt", "t-shirts", "tshirt", "tshirts", "tee", "tees"),
    ),
    _TextIntent(
        "sweater",
        (
            "sweater", "sweaters", "jumper", "jumpers", "cardigan", "cardigans",
            "pullover", "pullovers", "hoodie", "hoodies", "sweatshirt",
            "sweatshirts", "knitwear",
        ),
        (
            "sweater", "sweaters", "jumper", "cardigan", "cardigans",
            "sweatshirt", "sweatshirts", "hoodie", "hoodies", "knitwear",
        ),
    ),
    _TextIntent(
        "shirt",
        (
            "shirt", "shirts", "button-down", "button down", "button-up",
            "button up", "blouse", "blouses", "dress shirt", "dress shirts",
            "oxford shirt", "oxford shirts",
        ),
        ("shirt", "shirts", "blouse", "blouses"),
    ),
    _TextIntent(
        "bag",
        (
            "bag", "bags", "handbag", "handbags", "tote", "totes", "purse",
            "purses", "clutch", "clutches", "satchel", "satchels", "backpack",
            "backpacks", "crossbody", "wallet", "wallets", "shoulder bag",
            "shoulder bags", "tote bag", "tote bags", "clutch bag",
            "clutch bags", "crossbody bag", "crossbody bags", "duffel",
            "duffle", "weekender",
        ),
        (
            "bag", "bags", "handbag", "handbags", "tote", "totes", "purse",
            "purses", "clutch", "clutches", "satchel", "satchels", "backpack",
            "backpacks", "wallet", "wallets",
        ),
    ),
    _TextIntent(
        "dress",
        (
            "dress", "dresses", "gown", "gowns", "frock", "frocks", "sundress",
            "sundresses", "shirt dress", "shirt dresses", "sweater dress",
            "sweater dresses", "t-shirt dress", "t-shirt dresses",
            "maxi dress", "maxi dresses", "midi dress", "midi dresses",
        ),
        ("dress", "dresses", "gown", "gowns", "sundress", "sundresses"),
    ),
    _TextIntent(
        "jeans",
        ("jeans", "jean"),
        ("jeans", "jean"),
    ),
    _TextIntent(
        "trousers",
        (
            "trousers", "trouser", "pants", "pant", "chinos", "chino",
            "slacks", "sweatpants",
        ),
        ("trousers", "trouser", "pants", "chinos", "slacks", "sweatpants"),
    ),
    _TextIntent(
        "shorts",
        ("shorts",),
        ("shorts",),
    ),
    _TextIntent(
        "skirt",
        (
            "skirt", "skirts", "maxi skirt", "maxi skirts", "midi skirt",
            "midi skirts", "mini skirt", "mini skirts",
        ),
        ("skirt", "skirts"),
    ),
    _TextIntent(
        "leggings",
        ("leggings", "legging"),
        ("leggings", "legging"),
    ),
    _TextIntent(
        "jacket",
        (
            "jacket", "jackets", "blazer", "blazers", "bomber jacket",
            "bomber jackets", "denim jacket", "denim jackets", "leather jacket",
            "leather jackets",
        ),
        ("jacket", "jackets", "blazer", "blazers"),
    ),
    _TextIntent(
        "coat",
        (
            "coat", "coats", "trench", "trench coat", "trench coats",
            "overcoat", "overcoats", "peacoat", "peacoats", "parka", "parkas",
        ),
        ("coat", "coats", "trench", "overcoat", "peacoat", "parka", "parkas"),
    ),
    _TextIntent(
        "sneaker",
        (
            "sneaker", "sneakers", "trainer", "trainers", "running shoes",
            "running shoe", "gym shoes", "gym shoe",
        ),
        ("sneaker", "sneakers", "trainer", "trainers"),
    ),
    _TextIntent(
        "boot",
        ("boot", "boots", "bootie", "booties"),
        ("boot", "boots", "bootie", "booties"),
    ),
    _TextIntent(
        "sandal",
        (
            "sandal", "sandals", "chappal", "chappals", "slipper", "slippers",
            "flip flop", "flip flops", "espadrille", "espadrilles",
        ),
        ("sandal", "sandals", "slipper", "slippers", "espadrille", "espadrilles"),
    ),
    _TextIntent(
        "heel",
        ("heel", "heels", "pump", "pumps", "stiletto", "stilettos"),
        ("heel", "heels", "pump", "pumps", "stiletto", "stilettos"),
    ),
    _TextIntent(
        "flat",
        (
            "flat", "flats", "loafer", "loafers", "moccasin", "moccasins",
            "ballet flat", "ballet flats",
        ),
        ("flat", "flats", "loafer", "loafers", "moccasin", "moccasins"),
    ),
    _TextIntent(
        "shoe",
        ("shoe", "shoes", "footwear"),
        (
            "shoe", "shoes", "sneaker", "sneakers", "sandal", "sandals",
            "boot", "boots", "bootie", "booties", "pump", "pumps", "flat",
            "flats", "heel", "heels", "loafer", "loafers", "moccasin",
            "moccasins", "slipper", "slippers", "espadrille", "espadrilles",
            "footwear",
        ),
    ),
    _TextIntent(
        "top",
        (
            "top", "tops", "tank", "tanks", "camisole", "camisoles", "vest",
            "vests", "crop top", "crop tops", "tank top", "tank tops",
            "tube top", "tube tops", "toptee",
        ),
        (
            "top", "tops", "tank", "tanks", "camisole", "camisoles", "vest",
            "vests", "toptee",
        ),
    ),
)

# Query-time attribute vocabulary. Only Polyvore titles and FashionIQ captions
# carry these details; DeepFashion2 only has category metadata. Filtering is
# therefore soft and falls back when the catalogue has no attribute matches.
_ATTRIBUTE_TERMS: dict[str, tuple[str, ...]] = {
    "color": (
        "black", "white", "red", "blue", "navy", "green", "yellow", "pink",
        "purple", "brown", "beige", "tan", "grey", "gray", "orange", "gold",
        "golden", "silver", "burgundy", "maroon", "teal", "cream", "ivory",
        "khaki", "olive", "coral", "mint", "lavender", "peach", "nude",
        "rose", "wine", "charcoal", "taupe", "multicolor", "multicolour",
        "pastel",
    ),
    "material": (
        "leather", "denim", "cotton", "silk", "satin", "wool", "knit",
        "knitted", "linen", "suede", "velvet", "lace", "chiffon", "tweed",
        "fur", "faux leather", "patent leather", "vegan leather", "polyester",
        "cashmere", "corduroy", "mesh", "sequin", "sequined", "metallic",
        "rubber", "canvas", "straw",
    ),
    "pattern": (
        "floral", "striped", "stripe", "stripes", "plaid", "check", "checked",
        "checkered", "polka dot", "polka dots", "polka-dot", "leopard",
        "animal print", "geometric", "paisley", "tie-dye", "tie dye",
        "houndstooth", "camouflage", "embroidered", "graphic", "printed",
        "print",
    ),
    "style": (
        "formal", "casual", "oversized", "fitted", "slim", "skinny", "relaxed",
        "loose", "cropped", "high-waisted", "high waisted", "midi", "maxi",
        "mini", "bodycon", "a-line", "a line", "boho", "bohemian", "vintage",
        "athletic", "sporty", "strappy", "platform", "tailored",
        "party", "wedding", "business", "work", "cocktail", "evening",
        "summer", "winter", "beach", "holiday", "long sleeve", "short sleeve",
        "sleeveless",
    ),
    "brand": (
        "nike", "adidas", "puma", "reebok", "under armour", "new balance",
        "converse", "vans", "jordan", "gucci", "prada", "chanel", "dior",
        "louis vuitton", "fendi", "burberry", "versace", "armani",
        "calvin klein", "tommy hilfiger", "ralph lauren", "zara", "h&m",
        "mango", "topshop", "asos", "forever 21", "urban outfitters",
        "anthropologie", "free people", "christian louboutin", "jimmy choo",
        "michael kors", "coach", "kate spade", "tory burch", "marc jacobs",
        "hermes", "balenciaga", "givenchy", "valentino", "saint laurent",
        "yves saint laurent", "dolce gabbana", "dolce & gabbana",
        "bottega veneta", "acne studios", "alexander wang", "balmain",
        "chloe", "loewe", "celine", "miu miu", "ferragamo", "steve madden",
        "sam edelman", "j.crew", "j crew", "uniqlo", "gap", "levi's", "levis",
        "diesel", "superdry", "ted baker", "reiss", "river island",
        "missguided", "boohoo", "shein",
    ),
}

# Terms CLIP does not reliably recognise, rewritten before text encoding.
_QUERY_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bchappals?\b", re.IGNORECASE), "sandal"),
    (re.compile(r"\bjumpers?\b", re.IGNORECASE), "sweater"),
    (re.compile(r"\bfrocks?\b", re.IGNORECASE), "dress"),
    (re.compile(r"\bbooties?\b", re.IGNORECASE), "boots"),
    (re.compile(r"\btrainers?\b", re.IGNORECASE), "sneakers"),
)

_ATTRIBUTE_MIN_RESULTS = 3


@lru_cache(maxsize=1024)
def _term_pattern(term: str) -> re.Pattern[str]:
    """Compile a word-bounded, case-insensitive matcher for a catalogue term."""
    return re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)


def _has_term(haystack: str, term: str) -> bool:
    return _term_pattern(term).search(haystack) is not None


def _detect_text_intent(text: str) -> _TextIntent | None:
    """Return the most specific recognised fashion item type in the query."""
    best: tuple[tuple[int, int], _TextIntent] | None = None
    for priority, intent in enumerate(_TEXT_INTENTS):
        for term in intent.query_terms:
            if not _has_term(text, term):
                continue
            score = (len(term), -priority)
            if best is None or score > best[0]:
                best = (score, intent)
    return best[1] if best else None


def _parse_attributes(text: str) -> dict[str, tuple[str, ...]]:
    """Extract colour/material/pattern/style/brand terms from the query."""
    found: dict[str, tuple[str, ...]] = {}
    for group, terms in _ATTRIBUTE_TERMS.items():
        matched = tuple(term for term in terms if _has_term(text, term))
        if matched:
            found[group] = matched
    return found


def _rewrite_query_for_clip(text: str) -> str:
    for pattern, replacement in _QUERY_REWRITES:
        text = pattern.sub(replacement, text)
    return text


def _parse_text_query(text: str) -> _TextQueryPlan:
    intent = _detect_text_intent(text)
    return _TextQueryPlan(
        intent=intent.key if intent else None,
        category_terms=intent.category_terms if intent else (),
        attributes=_parse_attributes(text),
        clip_text=_rewrite_query_for_clip(text),
    )


def _intent_category_text(item: _ResultItem) -> str:
    meta = item.metadata or {}
    parts: list[str] = []
    for key in ("category", "category_group"):
        value = meta.get(key)
        if value:
            parts.append(str(value))
    categories = meta.get("categories")
    if isinstance(categories, (list, tuple)):
        parts.extend(str(value) for value in categories if value)
    elif categories:
        parts.append(str(categories))
    # Some catalogue rows lack a category but still have a descriptive title.
    if not parts and meta.get("text"):
        parts.append(str(meta["text"]))
    return " ".join(parts).lower()


def _matches_category(item: _ResultItem, category_terms: tuple[str, ...]) -> bool:
    haystack = _intent_category_text(item)
    return any(_has_term(haystack, term) for term in category_terms)


def _item_attribute_text(item: _ResultItem) -> str:
    """Descriptive text used for soft colour/material/pattern/style matching."""
    meta = item.metadata or {}
    parts: list[str] = []
    for key in ("text", "title", "name", "description"):
        value = meta.get(key)
        if value:
            parts.append(str(value))
    captions = meta.get("captions")
    if isinstance(captions, (list, tuple)):
        parts.extend(str(value) for value in captions if value)
    elif captions:
        parts.append(str(captions))
    parts.append(_intent_category_text(item))
    return " ".join(parts).lower()


def _attribute_coverage(item: _ResultItem, attributes: dict[str, tuple[str, ...]]) -> int:
    haystack = _item_attribute_text(item)
    return sum(
        1
        for terms in attributes.values()
        if any(_has_term(haystack, term) for term in terms)
    )


def _select_by_attributes(
    items: list[_ResultItem],
    attributes: dict[str, tuple[str, ...]],
) -> tuple[list[_ResultItem], bool]:
    """Prefer items whose metadata matches the query's fashion attributes.

    Returns the selected items and whether attribute filtering actually
    narrowed the candidate set. The highest attribute-coverage tier is used
    when it contains at least ``_ATTRIBUTE_MIN_RESULTS`` items; otherwise the
    next tier down is tried, and when no attribute match exists at all the
    category matches are returned unchanged (no over-filtering).
    """
    if not attributes or not items:
        return items, False

    coverages = [_attribute_coverage(item, attributes) for item in items]
    positive = [coverage for coverage in coverages if coverage > 0]
    # Too few attribute matches means the catalogue likely lacks this detail
    # (DeepFashion2 has no colour/material metadata, for example). Narrowing
    # to one or two items would over-filter, so keep the category matches.
    if len(positive) < _ATTRIBUTE_MIN_RESULTS:
        return items, False

    for threshold in range(max(positive), 0, -1):
        selected = [
            item
            for item, coverage in zip(items, coverages)
            if coverage >= threshold
        ]
        if len(selected) >= _ATTRIBUTE_MIN_RESULTS:
            return selected, True
    return items, False


def _build_pagination(items: list[dict], total: int, page: int, page_size: int) -> tuple[list[dict], dict]:
    """Apply pagination to items list and return (page_items, pagination_meta)."""
    total_pages = max(1, (total + page_size - 1) // page_size)
    offset = (page - 1) * page_size
    page_items = items[offset: offset + page_size]
    return page_items, {
        "page": page,
        "page_size": page_size,
        "total_results": total,
        "total_pages": total_pages,
        "has_next": page < total_pages,
        "has_previous": page > 1,
    }


def _image_url_for(dataset: str, item_id: str) -> str:
    """Build the API/image URL for a given dataset and item_id (abstraction)."""
    try:
        

        return f'/images/{dataset}/{item_id}'
    except Exception:
        return f"/images/{dataset}/{item_id}"


def _apply_min_score(items: list[_ResultItem], floor: float) -> list[_ResultItem]:
    """Drop items below an absolute-similarity relevance floor (0 disables)."""
    if floor <= 0:
        return items
    return [it for it in items if it.score >= floor]


def _balance_datasets(items: list[_ResultItem], top_k: int) -> list[_ResultItem]:
    """Order results by raw cosine similarity and optionally cap per dataset.

    Strategy:
      1. Sort by the *raw* cosine similarity (descending) so the displayed
         score sequence is monotonically non-increasing.
      2. Use configured dataset weights only to break exact ties.
      3. Optionally cap results per dataset (round-robin fill).
    """
    weights = settings.dataset_weights
    max_per_ds = settings.max_results_per_dataset

    ranked = sorted(
        items,
        key=lambda item: (item.score, weights.get(item.dataset, 1.0)),
        reverse=True,
    )

    if max_per_ds > 0:
        ds_count: dict[str, int] = {}
        balanced: list[_ResultItem] = []
        for item in ranked:
            dataset = item.dataset
            if ds_count.get(dataset, 0) < max_per_ds:
                balanced.append(item)
                ds_count[dataset] = ds_count.get(dataset, 0) + 1
            if len(balanced) >= top_k:
                break
        return balanced[:top_k]

    return ranked[:top_k]


def _add_image_urls(items: list[dict]) -> list[dict]:
    """Inject image_url into each item's metadata."""
    for item in items:
        meta = item.setdefault("metadata", {})
        if "image_url" not in meta:
            meta["image_url"] = _image_url_for(item["dataset"], item["item_id"])
    return items


class SearchService:
    """Async-safe wrapper around SemanticSearchEngine with caching."""

    def __init__(self):
        self._engine: _SearchEngine | None = None
        self._loaded = False

    def initialize(self):
        if self._loaded:
            return
        logger.info("Initializing SemanticSearchEngine...")
        self._engine = _SearchEngine()
        self._engine.load_indices()
        self._loaded = True
        logger.info("Engine initialized: %s", list(self._engine.indices.keys()))

    @property
    def engine(self) -> _SearchEngine:
        if not self._loaded or self._engine is None:
            self.initialize()
        return self._engine

    @property
    def loaded_datasets(self) -> list[str]:
        return list(self.engine.indices.keys()) if self._loaded else []

    @staticmethod
    def _item_to_dict(item: _ResultItem) -> dict:
        m = dict(item.metadata) if item.metadata else {}
        m.pop("dataset", None)
        return {"item_id": item.item_id, "score": item.score, "dataset": item.dataset, "metadata": m}

    def _run_and_paginate(self, search_fn, top_k: int, page: int, page_size: int,
                          cache=None, cache_key=None,
                          min_score: float = 0.0) -> dict[str, Any]:
        result = search_fn()
        # Apply balanced ranking
        balanced = _balance_datasets(result.items, top_k)
        balanced = _apply_min_score(balanced, min_score)
        items = [self._item_to_dict(i) for i in balanced]
        total = len(items)

        if cache and cache_key:
            cache.set(cache_key, {
                "items": items,
                "total": total,
                "query_type": result.query_type,
            })

        page_items, pagination = _build_pagination(items, total, page, page_size)
        return {
            "items": _add_image_urls(page_items),
            "pagination": pagination,
            "query_time_ms": result.query_time_ms,
            "query_type": result.query_type,
            "total_results": total,
            "score_meaning": SCORE_MEANING,
        }

    async def search_text(
        self, text: str, top_k: int = 20, datasets: list[str] | None = None,
        page: int = 1, page_size: int = 20,
    ) -> dict[str, Any]:
        plan = _parse_text_query(text)
        # Typed queries need a deeper pool so the metadata filters have enough
        # candidates to choose from before the bounded top_k cut. Attribute
        # filtering only refines a recognised item type; free-form queries keep
        # the normal behaviour so unknown terms are not over-filtered.
        needs_deep_pool = bool(plan.intent)
        search_depth = min(max(top_k * 60, 2000), 3000) if needs_deep_pool else top_k
        if plan.intent and plan.attributes:
            min_score = settings.min_similarity_text_attribute
        elif plan.intent:
            min_score = settings.min_similarity_text_intent
        else:
            min_score = settings.min_similarity_text

        def _search():
            result = self.engine.search_by_text(plan.clip_text, top_k=search_depth, datasets=datasets)
            items = result.items
            if plan.intent:
                items = [item for item in items if _matches_category(item, plan.category_terms)]
            if plan.intent and plan.attributes:
                items, _ = _select_by_attributes(items, plan.attributes)
            result.items = items
            return result

        if settings.cache_enabled:
            from app.services.cache_service import cache
            key = cache.make_key(prefix="text", text=text, top_k=top_k, datasets=str(datasets))
            cached = cache.get(key)
            if cached is not None:
                items, pagination = _build_pagination(cached["items"], cached["total"], page, page_size)
                return {
                    "items": _add_image_urls(items),
                    "pagination": pagination,
                    "query_time_ms": 0.0,
                    "query_type": cached["query_type"],
                    "total_results": cached["total"],
                    "score_meaning": SCORE_MEANING,
                }
            return self._run_and_paginate(_search, top_k, page, page_size, cache, key, min_score)
        return self._run_and_paginate(_search, top_k, page, page_size, min_score=min_score)

    async def search_image(
        self, image: Image.Image, top_k: int = 20, datasets: list[str] | None = None,
        page: int = 1, page_size: int = 20,
    ) -> dict[str, Any]:
        result = self.engine.search_by_image(image, top_k=top_k, datasets=datasets)
        balanced = _balance_datasets(result.items, top_k)
        balanced = _apply_min_score(balanced, settings.min_similarity_image)
        items = [self._item_to_dict(i) for i in balanced]
        total = len(items)
        page_items, pagination = _build_pagination(items, total, page, page_size)
        return {
            "items": _add_image_urls(page_items),
            "pagination": pagination,
            "query_time_ms": result.query_time_ms,
            "query_type": result.query_type,
            "total_results": total,
            "score_meaning": SCORE_MEANING,
        }

    async def search_sketch(
        self, sketch: Image.Image, top_k: int = 20,
        page: int = 1, page_size: int = 20,
    ) -> dict[str, Any]:
        """Search by a hand-drawn sketch.

        The sketch is first normalised with ``preprocess_sketch`` (dark strokes
        centered on a white background), then embedded with the shared CLIP
        image encoder and retrieved through the same FAISS pipeline used for
        real-image search — no separate retrieval architecture.
        """
        processed = preprocess_sketch(sketch)
        result = self.engine.search_by_image(processed, top_k=top_k)
        balanced = _balance_datasets(result.items, top_k)
        balanced = _apply_min_score(balanced, settings.min_similarity_sketch)
        items = [self._item_to_dict(i) for i in balanced]
        total = len(items)
        page_items, pagination = _build_pagination(items, total, page, page_size)
        return {
            "items": _add_image_urls(page_items),
            "pagination": pagination,
            "query_time_ms": result.query_time_ms,
            "query_type": "sketch",
            "total_results": total,
            "score_meaning": SCORE_MEANING,
        }

    async def search_multimodal(
        self, text: str, image: Image.Image, top_k: int = 20,
        datasets: list[str] | None = None, text_weight: float = 0.5,
        page: int = 1, page_size: int = 20,
    ) -> dict[str, Any]:
        text_emb = self.engine.model.encode_text(text)
        image_emb = self.engine.model.encode_image(image)
        fused = text_emb * text_weight + image_emb * (1.0 - text_weight)
        fused = fused / np.linalg.norm(fused)
        raw_items = self.engine._search_all(fused, top_k, datasets)[:top_k]
        balanced = _balance_datasets(raw_items, top_k)
        balanced = _apply_min_score(balanced, settings.min_similarity_multimodal)
        items_dict = [self._item_to_dict(i) for i in balanced]
        total = len(items_dict)
        page_items, pagination = _build_pagination(items_dict, total, page, page_size)
        return {
            "items": _add_image_urls(page_items),
            "pagination": pagination,
            "query_time_ms": 0.0,
            "query_type": "multimodal",
            "total_results": total,
            "score_meaning": SCORE_MEANING,
        }

    async def search_by_embedding(
        self, embedding: np.ndarray, top_k: int = 20,
        datasets: list[str] | None = None,
        page: int = 1, page_size: int = 20,
    ) -> dict[str, Any]:
        result = self.engine.search_by_embedding(embedding, top_k=top_k, datasets=datasets)
        balanced = _balance_datasets(result.items, top_k)
        items = [self._item_to_dict(i) for i in balanced]
        total = len(items)
        page_items, pagination = _build_pagination(items, total, page, page_size)
        return {
            "items": _add_image_urls(page_items),
            "pagination": pagination,
            "query_time_ms": result.query_time_ms,
            "query_type": result.query_type,
            "total_results": total,
            "score_meaning": SCORE_MEANING,
        }

    async def similar_items(
        self, item_id: str, dataset: str, top_k: int = 10,
        page: int = 1, page_size: int = 20,
    ) -> dict[str, Any]:
        index = self.engine.indices.get(dataset)
        if index is None:
            return {
                "items": [], "pagination": _build_pagination([], 0, page, page_size)[1],
                "query_time_ms": 0.0, "query_type": "similar", "total_results": 0,
                "score_meaning": SCORE_MEANING,
            }
        try:
            idx = index.item_ids.index(item_id)
        except ValueError:
            return {
                "items": [], "pagination": _build_pagination([], 0, page, page_size)[1],
                "query_time_ms": 0.0, "query_type": "similar", "total_results": 0,
                "score_meaning": SCORE_MEANING,
            }

        emb = np.load(self._embedding_path_for(dataset))[idx]
        raw_items = self.engine._search_all(emb, top_k + 1, [dataset])
        raw_items = [i for i in raw_items if i.item_id != item_id][:top_k]
        items_dict = [self._item_to_dict(i) for i in raw_items]
        total = len(items_dict)
        page_items, pagination = _build_pagination(items_dict, total, page, page_size)
        return {
            "items": _add_image_urls(page_items),
            "pagination": pagination,
            "query_time_ms": 0.0,
            "query_type": "similar",
            "total_results": total,
            "score_meaning": SCORE_MEANING,
        }

    def get_dataset_stats(self) -> list[dict]:
        return [
            {
                "name": name,
                "items": idx.size,
                "index_type": idx.index_type or "Flat",
                "embedding_dim": idx.embedding_dim or 512,
            }
            for name, idx in self.engine.indices.items()
        ]

    def get_embedding_dim(self) -> int:
        return getattr(self.engine.model, "embedding_dim", 512)

    @staticmethod
    def _embedding_path_for(dataset: str) -> Path:
        base = _project_root / "embeddings"
        paths = {
            "deepfashion2": base / "image_embeddings.npy",
            "fashioniq": base / "fashioniq" / "image_embeddings.npy",
            "polyvore": base / "polyvore" / "image_embeddings.npy",
        }
        return paths.get(dataset, base / "image_embeddings.npy")


search_service = SearchService()
