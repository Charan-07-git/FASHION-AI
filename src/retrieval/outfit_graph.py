"""
Polyvore Outfit Graph — preserves outfit relationships for compatibility,
completion, and recommendation tasks.

Builds an in-memory graph from the xthan Polyvore dataset JSON files,
linking items to outfits and outfits to compatible alternatives.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


class OutfitGraph:
    """In-memory outfit relationship graph.

    Provides:
      - item → outfit membership
      - outfit → items
      - outfit similarity via shared items / categories
      - compatibility scores for item pairs
      - fill-in-the-blank support
    """

    def __init__(self, data_dir: Path | str | None = None):
        if data_dir is None:
            data_dir = Path.home() / "fashion-ai-project" / "datasets" / "Polyvore"
        self.data_dir = Path(data_dir)

        self.outfits: list[dict] = []               # raw outfit dicts
        self.outfit_by_id: dict[str, dict] = {}      # set_id → outfit
        self.items_in_outfit: dict[str, list[str]] = {}  # set_id → [item_ids]
        self.outfit_of_item: dict[str, str] = {}     # item_id → set_id
        self.item_categories: dict[str, int] = {}     # item_id → categoryid
        self.compatibility: list[dict] = []           # [{label, items}]

        self._load()

    def _load(self):
        splits = []
        for name in ("train_no_dup", "valid_no_dup", "test_no_dup"):
            p = self.data_dir / f"{name}.json"
            if p.exists():
                with open(p) as f:
                    splits.extend(json.load(f))
        self.outfits = splits

        for outfit in splits:
            sid = str(outfit["set_id"])
            self.outfit_by_id[sid] = outfit
            item_ids = []
            for it in outfit["items"]:
                iid = f"{sid}_{it['index']}"
                item_ids.append(iid)
                self.outfit_of_item[iid] = sid
                self.item_categories[iid] = it.get("categoryid", 0)
            self.items_in_outfit[sid] = item_ids

        # Compatibility labels
        compat_path = self.data_dir / "fashion_compatibility_prediction.txt"
        if compat_path.exists():
            with open(compat_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        self.compatibility.append({
                            "label": int(parts[0]),
                            "items": parts[1:],
                        })

        logger.info(
            "OutfitGraph: %d outfits, %d items, %d compatibility pairs",
            len(self.outfit_by_id), len(self.outfit_of_item), len(self.compatibility),
        )

    # ── Item lookups ────────────────────────────────────────────────────────
    def get_outfit_id(self, item_id: str) -> str | None:
        return self.outfit_of_item.get(item_id)

    def get_outfit_items(self, item_id: str) -> list[str]:
        oid = self.get_outfit_id(item_id)
        return self.items_in_outfit.get(oid, []) if oid else []

    def get_outfit(self, outfit_id: str) -> dict | None:
        return self.outfit_by_id.get(outfit_id)

    # ── Comparison ──────────────────────────────────────────────────────────
    def items_in_same_outfit(self, item_a: str, item_b: str) -> bool:
        oa = self.get_outfit_id(item_a)
        ob = self.get_outfit_id(item_b)
        return oa is not None and oa == ob

    def outfit_jaccard_similarity(self, outfit_a: str, outfit_b: str) -> float:
        """Jaccard similarity between two outfits based on category distribution."""
        items_a = set(self.items_in_outfit.get(outfit_a, []))
        items_b = set(self.items_in_outfit.get(outfit_b, []))
        if not items_a or not items_b:
            return 0.0
        cats_a = frozenset(self.item_categories.get(i, 0) for i in items_a)
        cats_b = frozenset(self.item_categories.get(i, 0) for i in items_b)
        intersection = cats_a & cats_b
        union = cats_a | cats_b
        return len(intersection) / len(union) if union else 0.0

    def compatible_items(self, item_id: str) -> list[str]:
        """Return items that are in the same outfit as the given item."""
        return [i for i in self.get_outfit_items(item_id) if i != item_id]

    def recommend_for_item(self, item_id: str, top_k: int = 10) -> list[dict]:
        """Recommend compatible items based on outfit co-occurrence with category diversity."""
        outfit_id = self.get_outfit_id(item_id)
        if not outfit_id:
            return []

        my_cat = self.item_categories.get(item_id, 0)
        candidates: list[tuple[str, float]] = []

        # Look at all items in the same outfit
        for peer_id in self.items_in_outfit.get(outfit_id, []):
            if peer_id == item_id:
                continue
            score = 1.0
            if self.item_categories.get(peer_id, 0) != my_cat:
                score = 1.5  # bonus for cross-category recommendation
            candidates.append((peer_id, score))

        # Also look at items from similar outfits (shared category structure)
        my_items_cats = frozenset(
            self.item_categories.get(i, 0) for i in self.items_in_outfit.get(outfit_id, [])
        )
        scored_similar: dict[str, float] = {}
        for oid, items in self.items_in_outfit.items():
            if oid == outfit_id:
                continue
            other_cats = frozenset(self.item_categories.get(i, 0) for i in items)
            overlap = len(my_items_cats & other_cats)
            if overlap >= 2:
                for iid in items:
                    if iid not in self.outfit_of_item:
                        continue
                    scored_similar[iid] = scored_similar.get(iid, 0) + overlap * 0.3

        for iid, score in scored_similar.items():
            if iid != item_id:
                candidates.append((iid, score))

        # Deduplicate and sort
        seen: set[str] = set()
        deduped: list[tuple[str, float]] = []
        for iid, score in candidates:
            if iid not in seen:
                seen.add(iid)
                deduped.append((iid, score))

        deduped.sort(key=lambda x: -x[1])
        return [{"item_id": iid, "score": round(s, 4)} for iid, s in deduped[:top_k]]


# Singleton
_outfit_graph: OutfitGraph | None = None


def get_outfit_graph() -> OutfitGraph:
    global _outfit_graph
    if _outfit_graph is None:
        _outfit_graph = OutfitGraph()
    return _outfit_graph
