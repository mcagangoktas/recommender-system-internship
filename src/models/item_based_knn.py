"""
item_based_knn.py
------------------
Memory-based collaborative filtering (cosine similarity, brute-force NN
since the interaction matrix is sparse). Falls back to popularity for
cold-start users.
"""

from __future__ import annotations
from typing import List, Dict
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .base import BaseRecommender
from .popularity import PopularityRecommender
from ..util.evaluation import build_interaction_matrix


class ItemBasedKNNRecommender(BaseRecommender):
    def __init__(self, n_neighbors: int = 20, weights: Dict[str, float] = None, exclude_seen: bool = True):
        """
        exclude_seen: if True (default), items the user has already
        interacted with in train are removed from the recommendation
        list. If set to False, the model can also recommend these items
        -> in some use cases (e.g. re-applying to a job listing,
        repeat-purchased products), recommending something already seen
        is valid behavior; in that case False should be tested.
        """
        self.n_neighbors = n_neighbors
        self.weights = weights or {"click": 1.0, "purchase": 5.0}
        self.exclude_seen = exclude_seen

        self.model: NearestNeighbors | None = None
        self.user_item_matrix = None
        self.user_index: Dict = {}
        self.item_index: Dict = {}
        self.index_to_item: Dict = {}
        self._fallback = PopularityRecommender(weights=self.weights)

    def fit(self, train_df: pd.DataFrame, user_col: str = "client_id",
            item_col: str = "item_id", **kwargs) -> None:
        self.user_item_matrix, self.user_index, self.item_index = build_interaction_matrix(
            train_df, user_col=user_col, item_col=item_col, weights=self.weights,
        )
        self.index_to_item = {v: k for k, v in self.item_index.items()}

        # Transpose the matrix for item similarity -> rows = items, columns = users
        item_user_matrix = self.user_item_matrix.T.tocsr()

        self.model = NearestNeighbors(metric="cosine", algorithm="brute")
        self.model.fit(item_user_matrix)
        self._item_user_matrix = item_user_matrix

        # Precompute neighbors for ALL items once (single batch call) and
        # cache them, instead of calling kneighbors() per user at recommend time.
        n_items = item_user_matrix.shape[0]
        n_neighbors = min(self.n_neighbors + 1, n_items)  # +1: the item itself will also be dropped
        distances, neighbor_idxs = self.model.kneighbors(
            item_user_matrix, n_neighbors=n_neighbors
        )

        self._item_neighbors: Dict[int, List[tuple]] = {}
        for item_idx in range(n_items):
            neighbors = []
            for dist, n_idx in zip(distances[item_idx], neighbor_idxs[item_idx]):
                if n_idx == item_idx:
                    continue
                neighbors.append((n_idx, 1 - dist))  # (neighbor_index, similarity)
            self._item_neighbors[item_idx] = neighbors

        # Popularity list to fall back to in the cold-start case
        self._fallback.fit(train_df, item_col=item_col)

    def recommend(self, user_id, k: int = 10) -> List:
        return [item for item, _ in self.recommend_scores(user_id, k=k)]

    def recommend_scores(self, user_id, k: int = 10) -> List:
        """Same ranking as recommend(), but returns (item_id, raw_score) pairs.
        Note: popularity-fallback scores are on a different scale than the
        collaborative cosine-similarity scores -- don't mix them without normalizing."""
        if self.model is None:
            raise RuntimeError("Model has not been fit yet.")

        if user_id not in self.user_index:
            # New user -> cold start, fall back to the popularity list
            return self._fallback.recommend_scores(user_id, k=k)

        u_idx = self.user_index[user_id]
        user_row = self.user_item_matrix[u_idx]
        interacted_items = set(user_row.indices)

        if len(interacted_items) == 0:
            return self._fallback.recommend_scores(user_id, k=k)

        # No more kneighbors() calls here -> just a lookup into the table
        # precomputed during fit() (O(1) lookup).
        candidate_scores: Dict[int, float] = {}
        for item_idx in interacted_items:
            weight = user_row[0, item_idx]
            for n_idx, similarity in self._item_neighbors.get(item_idx, []):
                if self.exclude_seen and n_idx in interacted_items:
                    continue
                candidate_scores[n_idx] = candidate_scores.get(n_idx, 0.0) + similarity * weight

        # When exclude_seen=False, items the user has already interacted
        # with must ALSO be added as candidates themselves (the loop
        # above only adds their neighbors, not the item itself).
        if not self.exclude_seen:
            for item_idx in interacted_items:
                weight = user_row[0, item_idx]
                candidate_scores[item_idx] = candidate_scores.get(item_idx, 0.0) + weight

        if not candidate_scores:
            return self._fallback.recommend_scores(user_id, k=k)

        ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        return [(self.index_to_item[idx], score) for idx, score in ranked[:k]]
