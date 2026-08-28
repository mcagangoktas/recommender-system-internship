"""
hybrid_cold_start.py
----------------------
Combines candidate lists + scores from the collaborative (item_knn) and
content-based (BM25) models into a single reranked list. Cold items
naturally rise because content-based scoring works from text alone even
when item_knn has little/no signal.

Two combination strategies:
  "weighted" -- min-max normalized scores per model, combined as
      alpha * collab_norm + (1-alpha) * content_norm
  "rrf" -- Reciprocal Rank Fusion, uses only rank (not raw score):
      sum_over_models( 1 / (rrf_k + rank_in_model) )
"""
from __future__ import annotations
from typing import Dict, List
import pandas as pd

from .base import BaseRecommender
from .item_based_knn import ItemBasedKNNRecommender
from .bm25_content import BM25ContentRecommender
# To use SBERT instead of BM25, swap the import above for:
# from .embedding_content import SBERTContentRecommender


class HybridColdStartRecommender(BaseRecommender):
    def __init__(
        self,
        n_neighbors: int = 80,
        weights: Dict[str, float] = None,
        exclude_seen: bool = True,
        strategy: str = "weighted",
        alpha: float = 0.5,
        rrf_k: int = 60,
        n_candidates_multiplier: int = 3,
    ):
        """
        strategy: "weighted" or "rrf" (see the module docstring above).
        alpha: only used when strategy="weighted". Weight given to
            collab (0-1). 1-alpha goes to content.
        rrf_k: only used when strategy="rrf". Standard default: 60.
        n_candidates_multiplier: k * this_number candidates (with scores)
            are requested from each sub-model; reranking is done over
            this pool.
        """
        if strategy not in ("weighted", "rrf"):
            raise ValueError(f"strategy must be 'weighted' or 'rrf', got: {strategy}")

        self.n_neighbors = n_neighbors
        self.weights = weights or {"click": 1.0, "purchase": 5.0}
        self.exclude_seen = exclude_seen
        self.strategy = strategy
        self.alpha = alpha
        self.rrf_k = rrf_k
        self.n_candidates_multiplier = n_candidates_multiplier

        self._collab = ItemBasedKNNRecommender(
            n_neighbors=n_neighbors, weights=self.weights, exclude_seen=exclude_seen
        )
        self._content = BM25ContentRecommender(n_neighbors=n_neighbors, weights=self.weights)

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None,
            user_col: str = "client_id", item_col: str = "item_id", **kwargs) -> None:
        if items_df is None:
            raise ValueError(
                "HybridColdStartRecommender requires item_information data "
                "for the BM25 sub-model. Make sure --items-file is set correctly in main.py."
            )
        self._collab.fit(train_df, user_col=user_col, item_col=item_col)
        self._content.fit(train_df, items_df=items_df, user_col=user_col, item_col=item_col)

    def warm_cache(self, user_ids: list, chunk_size: int = 50_000) -> None:
        """main.py only calls warm_cache() on the top-level model, so we
        manually delegate to both sub-models here."""
        self._collab.warm_cache(user_ids)
        self._content.warm_cache(user_ids, chunk_size=chunk_size)

    def recommend(self, user_id, k: int = 10) -> List:
        n_cand = k * self.n_candidates_multiplier

        collab_scores: Dict = dict(self._collab.recommend_scores(user_id, k=n_cand))
        content_scores: Dict = dict(self._content.recommend_scores(user_id, k=n_cand))

        candidates = set(collab_scores) | set(content_scores)
        if not candidates:
            return self._collab.recommend(user_id, k=k)

        if self.strategy == "weighted":
            combined = self._weighted_combine(collab_scores, content_scores, candidates)
        else:
            combined = self._rrf_combine(collab_scores, content_scores)

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return [item for item, _ in ranked[:k]]

    def _weighted_combine(self, collab_scores: Dict, content_scores: Dict, candidates: set) -> Dict:
        collab_norm = self._minmax_normalize(collab_scores)
        content_norm = self._minmax_normalize(content_scores)

        combined = {}
        for item in candidates:
            combined[item] = (
                self.alpha * collab_norm.get(item, 0.0)
                + (1.0 - self.alpha) * content_norm.get(item, 0.0)
            )
        return combined

    def _rrf_combine(self, collab_scores: Dict, content_scores: Dict) -> Dict:
        collab_ranks = self._ranks_of(collab_scores)
        content_ranks = self._ranks_of(content_scores)

        combined: Dict = {}
        for item, rank in collab_ranks.items():
            combined[item] = combined.get(item, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for item, rank in content_ranks.items():
            combined[item] = combined.get(item, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        return combined

    @staticmethod
    def _minmax_normalize(scores: Dict) -> Dict:
        if not scores:
            return {}
        values = list(scores.values())
        lo, hi = min(values), max(values)
        if hi == lo:
            return {item: 1.0 for item in scores}
        return {item: (v - lo) / (hi - lo) for item, v in scores.items()}

    @staticmethod
    def _ranks_of(scores: Dict) -> Dict:
        ordered = sorted(scores, key=lambda item: scores[item], reverse=True)
        return {item: rank for rank, item in enumerate(ordered)}
