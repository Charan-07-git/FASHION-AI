"""Recommendation service — outfit intelligence, compatibility, FITB."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.services.search_service import search_service
from src.retrieval.outfit_graph import get_outfit_graph

logger = logging.getLogger(__name__)


class RecommendationService:
    """Outfit intelligence service.

    Combines the Polyvore outfit graph with CLIP/FAISS embeddings for
    hybrid visual + structural recommendations.
    """

    def __init__(self):
        self.graph = get_outfit_graph()
        self._polyvore_embs: np.ndarray | None = None
        self._polyvore_row_of: dict[str, int] | None = None

    @property
    def polyvore_embs(self) -> np.ndarray | None:
        if self._polyvore_embs is None:
            p = search_service._embedding_path_for("polyvore")
            if p.exists():
                self._polyvore_embs = np.load(p)
                logger.info(
                    "Loaded polyvore image embeddings (%d vectors) from %s",
                    self._polyvore_embs.shape[0],
                    p,
                )
            else:
                logger.warning(
                    "Polyvore image embeddings not found at %s — visual scoring disabled",
                    p,
                )
        return self._polyvore_embs

    @property
    def _polyvore_row_map(self) -> dict[str, int] | None:
        """item_id -> row index in the polyvore embeddings, cached (index is static).

        Avoids repeated O(n) ``list.index`` scans over ~94k item_ids, which
        become prohibitive when the visual layer is enabled (e.g. similar_outfits
        touches every outfit).
        """
        if self._polyvore_row_of is None:
            index = search_service.engine.indices.get("polyvore")
            if index is None:
                return None
            self._polyvore_row_of = {iid: i for i, iid in enumerate(index.item_ids)}
        return self._polyvore_row_of

    # ── Compatible item recommendations ─────────────────────────────────────
    async def recommend_compatible(
        self, item_id: str, top_k: int = 10
    ) -> list[dict]:
        """Recommend items compatible with the given item using outfit graph."""
        graph_recs = self.graph.recommend_for_item(item_id, top_k=top_k * 2)
        if not graph_recs:
            return []

        # Boost by visual similarity using CLIP embeddings
        embs = self.polyvore_embs
        row_of = self._polyvore_row_map
        if embs is not None and row_of is not None:
            try:
                if item_id not in row_of:
                    return graph_recs[:top_k]
                query_emb = embs[row_of[item_id]]

                # Direct cosine similarity between the query and EACH graph
                # peer. (Previously peers were looked up inside the top-k
                # visual-search hits, which rarely contain same-outfit items,
                # so visual_score was almost always 0 and the visual layer
                # did not contribute.)
                for rec in graph_recs:
                    peer_row = row_of.get(rec["item_id"])
                    vis = float(query_emb @ embs[peer_row]) if peer_row is not None else 0.0
                    rec["visual_score"] = round(vis, 4)
                    rec["hybrid_score"] = round(rec["score"] * 0.4 + vis * 0.6, 4)
                graph_recs.sort(key=lambda x: -x.get("hybrid_score", x["score"]))
            except Exception as exc:
                logger.warning("Visual scoring failed for %s: %s", item_id, exc)

        return graph_recs[:top_k]

    # ── Fill-in-the-blank ───────────────────────────────────────────────────
    async def fill_in_the_blank(
        self, question: list[str], answers: list[str], top_k: int = 5
    ) -> dict[str, Any]:
        """Solve a FITB question: given a partial outfit, rank the answer items."""
        if not question or not answers:
            return {"question": question, "answers": answers, "ranked_answers": []}

        # Encode the question items as a mean embedding
        embs = self.polyvore_embs
        row_of = self._polyvore_row_map
        if embs is None or row_of is None:
            return {"question": question, "answers": answers, "ranked_answers": []}

        question_vecs = []
        for iid in question:
            idx = row_of.get(iid)
            if idx is not None:
                question_vecs.append(embs[idx])

        if not question_vecs:
            return {"question": question, "answers": answers, "ranked_answers": []}

        query = np.mean(question_vecs, axis=0)
        query = query / np.linalg.norm(query)

        # Score each answer by similarity to the question embedding
        scored = []
        for aid in answers:
            idx = row_of.get(aid)
            if idx is not None:
                score = float(np.dot(query, embs[idx]))
                scored.append({"item_id": aid, "score": round(score, 4)})
            else:
                scored.append({"item_id": aid, "score": 0.0})

        scored.sort(key=lambda x: -x["score"])
        return {
            "question": question,
            "answers": answers,
            "ranked_answers": scored[:top_k],
            "correct_answer": answers[0] if answers else None,
            "is_correct_top1": scored[0]["item_id"] == answers[0] if scored else False,
        }

    # ── Outfit compatibility scoring ─────────────────────────────────────────
    async def score_compatibility(self, item_ids: list[str]) -> dict[str, Any]:
        """Score whether a set of items form a compatible outfit.

        Uses a combination of:
          - Outfit graph co-occurrence statistics
          - CLIP embedding similarity / diversity
        """
        if len(item_ids) < 2:
            return {"items": item_ids, "compatibility_score": 0.0, "details": {}}

        embs = self.polyvore_embs
        row_of = self._polyvore_row_map

        graph_coverage = 0.0
        pair_count = 0
        for i, a in enumerate(item_ids):
            for b in item_ids[i + 1:]:
                pair_count += 1
                if self.graph.items_in_same_outfit(a, b):
                    graph_coverage += 1.0

        graph_score = graph_coverage / max(pair_count, 1)

        # Visual coherence: mean pairwise similarity
        vis_score = 0.0
        if embs is not None and row_of is not None:
            vecs = []
            for iid in item_ids:
                idx = row_of.get(iid)
                if idx is not None:
                    vecs.append(embs[idx])
            if len(vecs) >= 2:
                mat = np.stack(vecs)
                sims = mat @ mat.T
                n = len(vecs)
                vis_score = (np.sum(sims) - n) / (n * (n - 1)) if n > 1 else 0.0

        hybrid = graph_score * 0.5 + float(vis_score) * 0.5

        return {
            "items": item_ids,
            "compatibility_score": round(hybrid, 4),
            "details": {
                "graph_cooccurrence_score": round(graph_score, 4),
                "visual_coherence_score": round(float(vis_score), 4),
                "num_pairs": pair_count,
                "cooccurring_pairs": int(graph_coverage),
            },
        }

    # ── Outfit similarity ────────────────────────────────────────────────────
    async def similar_outfits(
        self, outfit_id: str, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Find similar outfits using graph-based Jaccard + visual similarity."""
        outfit = self.graph.get_outfit(outfit_id)
        if not outfit:
            return []

        outfit_items = self.graph.items_in_outfit.get(outfit_id, [])
        if not outfit_items:
            return []

        # Visual: mean embedding of all items in the outfit
        embs = self.polyvore_embs
        row_of = self._polyvore_row_map
        query = None
        if embs is not None and row_of is not None:
            vecs = []
            for iid in outfit_items:
                idx = row_of.get(iid)
                if idx is not None:
                    vecs.append(embs[idx])
            if vecs:
                query = np.mean(vecs, axis=0)
                query = query / np.linalg.norm(query)

        # Score all other outfits
        scored: list[tuple[str, float]] = []
        for oid in self.graph.items_in_outfit:
            if oid == outfit_id:
                continue
            jaccard = self.graph.outfit_jaccard_similarity(outfit_id, oid)
            if query is not None and embs is not None and row_of is not None:
                other_items = self.graph.items_in_outfit[oid]
                ovecs = []
                for iid in other_items:
                    idx = row_of.get(iid)
                    if idx is not None:
                        ovecs.append(embs[idx])
                if ovecs:
                    oquery = np.mean(ovecs, axis=0)
                    oquery = oquery / np.linalg.norm(oquery)
                    vis_sim = float(np.dot(query, oquery))
                    hybrid = jaccard * 0.3 + vis_sim * 0.7
                    scored.append((oid, hybrid))
            else:
                scored.append((oid, jaccard))

        scored.sort(key=lambda x: -x[1])
        return [
            {
                "outfit_id": oid,
                "score": round(s, 4),
                "num_items": len(self.graph.items_in_outfit.get(oid, [])),
            }
            for oid, s in scored[:top_k]
        ]


# Singleton
recommendation_service = RecommendationService()
