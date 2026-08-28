"""User-Based KNN recommender (kept for comparison; see README for why
it was ultimately dropped in favor of Item-Based KNN -- does not scale
to a large user base)."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .base import BaseRecommender
from .popularity import PopularityRecommender
from ..util.evaluation import build_interaction_matrix

class UserBasedKNNRecommender(BaseRecommender):
    """Recommends items liked by a user's nearest neighbors (cosine similarity
    over the user-item interaction matrix). O(n_users^2) at query time."""

    def __init__(self, n_neighbors=20, weights=None):
        self.n_neighbors = n_neighbors
        self.weights = weights or {'click': 1, 'purchase': 5}

        self.model = None
        self.user_item_matrix = None
        self.user_index = {}
        self.item_index = {}
        self.index_to_item = {}
        self._fallback = PopularityRecommender(weights=self.weights)


    def fit(self, train_df, user_col='client_id', item_col='item_id', **kwargs):
        self.user_item_matrix, self.user_index, self.item_index = build_interaction_matrix(
            train_df, user_col=user_col, item_col=item_col, weights=self.weights
        )
        self.index_to_item = {v: k for k, v in self.item_index.items()}
        
        self.model = NearestNeighbors(metric='cosine', algorithm='brute')
        self.model.fit(self.user_item_matrix)

        self._user_neighbors_cache = {}

        self._fallback.fit(train_df, item_col=item_col)


    def warm_cache(self, user_ids):
        """Precompute and cache nearest neighbors for a batch of users."""
        indices = [self.user_index[uid] for uid in user_ids if uid in self.user_index]
        indices = [idx for idx in indices if idx not in self._user_neighbors_cache]
        if not indices:
            return
        
        n_users = self.user_item_matrix.shape[0]
        n_neighbors = min(self.n_neighbors + 1, n_users)
        submatrix = self.user_item_matrix[indices]
        distances, neighbor_idxs = self.model.kneighbors(submatrix, n_neighbors=n_neighbors)

        for row_pos, u_idx in enumerate(indices):
            neighbors = []
            for dist, n_idx in zip(distances[row_pos], neighbor_idxs[row_pos]):
                if n_idx == u_idx:
                    continue
                neighbors.append((n_idx, 1 - dist))
            self._user_neighbors_cache[u_idx] = neighbors

    
    def _get_neighbors(self, u_idx):
        if u_idx in self._user_neighbors_cache:
            return self._user_neighbors_cache[u_idx]
        
        n_users = self.user_item_matrix.shape[0]
        n_neighbors = min(self.n_neighbors + 1, n_users)
        distances, neighbor_idxs = self.model.kneighbors(
            self.user_item_matrix[u_idx], n_neighbors=n_neighbors
        )

        neighbors = []
        for dist, n_idx in zip(distances[0], neighbor_idxs[0]):
            if n_idx == u_idx:
                continue
            neighbors.append((n_idx, 1 - dist))

        self._user_neighbors_cache[u_idx] = neighbors
        return neighbors
    
    
    def recommend(self, user_id, k=10):
        if self.model is None:
            raise RuntimeError('Model has not been fit yet.')

        if user_id not in self.user_index:
            return self._fallback.recommend(user_id, k=k)
        
        u_idx = self.user_index[user_id]
        own_row = self.user_item_matrix[u_idx]
        interacted = set(own_row.indices)

        neighbors = self._get_neighbors(u_idx)
        if not neighbors:
            return self._fallback.recommend(user_id, k=k)
        
        candidate_scores = {}
        for n_idx, similarity in neighbors:
            neighbor_row = self.user_item_matrix[n_idx]
            for item_idx, weight in zip(neighbor_row.indices, neighbor_row.data):
                if item_idx in interacted:
                    continue
                candidate_scores[item_idx] = candidate_scores.get(item_idx, 0) + similarity * weight
        
        if not candidate_scores:
            return self._fallback(user_id, k=k)
        
        ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        return [self.index_to_item[idx] for idx, _ in ranked[:k]]
