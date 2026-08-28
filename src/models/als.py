"""From-scratch Alternating Least Squares (ALS) implementation for
implicit-feedback collaborative filtering (Hu, Koren & Volinsky, 2008)."""

import numpy as np
import pandas as pd

from .base import BaseRecommender
from .popularity import PopularityRecommender
from ..util.evaluation import build_interaction_matrix


class ALSRecommender(BaseRecommender):
    """Implicit-feedback ALS, solved via alternating ridge regression.

    Falls back to `PopularityRecommender` for users unseen at fit time.
    """

    def __init__(self, n_factors=20, n_iterations=10, regularization=0.1, alpha=40, weights=None):
        self.n_factors = n_factors
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.alpha = alpha
        self.weights = weights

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

        R = self.user_item_matrix.tocsr()
        R_items = R.T.tocsr()
        n_users, n_items = R.shape
        f = self.n_factors

        rng = np.random.default_rng(1)
        X = rng.normal(scale=0.01, size=(n_users, f))
        Y = rng.normal(scale=0.01, size=(n_items, f))
        lambda_I = self.regularization * np.eye(f)

        for iteration in range(self.n_iterations):
            YtY = Y.T @ Y
            for u in range(n_users):
                start, end = R.indptr[u], R.indptr[u+1]
                if start == end:
                    continue
                item_idx = R.indices[start:end]
                r_values = R.data[start:end]
                conf_minus_1 = self.alpha * r_values

                Yu = Y[item_idx]
                A = YtY + (Yu * conf_minus_1[:, None]).T @ Yu + lambda_I
                b = Yu.T @ (conf_minus_1 + 1)
                X[u] = np.linalg.solve(A, b)

            XtX = X.T @ X
            for i in range(n_items):
                start, end = R_items.indptr[i], R_items.indptr[i+1]
                if start == end:
                    continue
                user_idx = R_items.indices[start:end]
                r_values = R_items.data[start:end]
                conf_minus_1 = self.alpha * r_values

                Xi = X[user_idx]
                A = XtX + (Xi * conf_minus_1[:, None]).T @ Xi + lambda_I
                b = Xi.T @ (conf_minus_1 + 1)
                Y[i] = np.linalg.solve(A, b)

            print(f' [ALS] iteration {iteration + 1}/{self.n_iterations} complete.')

        self.user_factors = X
        self.item_factors = Y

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
