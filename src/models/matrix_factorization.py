"""Matrix Factorization recommender based on truncated SVD."""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from .base import BaseRecommender
from .popularity import PopularityRecommender
from ..util.evaluation import build_interaction_matrix


class MatrixFactorizationRecommender(BaseRecommender):
    """Collaborative filtering via truncated SVD on the user-item matrix.

    Falls back to `PopularityRecommender` for users unseen at fit time.
    """

    def __init__(self, n_factors=50, weights=None):
        self.n_factors = n_factors
        self.weights = weights or {'click': 1, 'purchase': 5}

        self.user_item_matrix = None
        self.user_index = {}
        self.item_index = {}
        self.index_to_item = {}

        self.user_factors = None
        self.item_factors = None
        self._fallback = PopularityRecommender(weights=self.weights)

    def fit(self, train_df, user_col='client_id', item_col='item_id', **kwargs):
        self.user_item_matrix, self.user_index, self.item_index = build_interaction_matrix(
            train_df, user_col=user_col, item_col=item_col, weights=self.weights
        )
        self.index_to_item = {v: k for k, v in self.item_index.items()}

        n_users, n_items = self.user_item_matrix.shape

        k = min(self.n_factors, min(n_users, n_items) - 1)
        k = max(k, 1)

        U, sigma, Vt = svds(self.user_item_matrix.astype(np.float64), k=k)

        sigma = sigma[::-1]
        U = U[:, ::-1]
        Vt = Vt[::-1, :]

        self.user_factors = U * sigma
        self.item_factors = Vt.T

        self._fallback.fit(train_df, item_col=item_col)

    def recommend(self, user_id, k=10):
        if self.user_factors is None:
            raise RuntimeError('Model has not been fit yet.')

        if user_id not in self.user_index:
            return self._fallback.recommend(user_id, k=k)

        u_idx = self.user_index[user_id]
        scores = self.user_factors[u_idx] @ self.item_factors.T

        already_interacted = set(self.user_item_matrix[u_idx].indices)
        if already_interacted:
            scores = scores.copy()
            scores[list(already_interacted)] = -np.inf

        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [self.index_to_item[idx] for idx in top_indices if scores[idx] != -np.inf]
