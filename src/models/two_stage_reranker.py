"""
two_stage_reranker.py
------------------------
Two-stage hybrid: item_knn + BM25 each produce candidates with scores
(Stage 1), then a LightGBM model reranks those candidates using features
like collab/content score, rank, item popularity, and "in both lists"
(Stage 2).

To avoid leakage, LightGBM is trained on an INNER split of train_df
(inner_train for candidate generation, inner_label for positive labels),
never on the actual test_df. After training, the serve-time item_knn/BM25
models are refit on the full train_df for better candidate generation.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np
import pandas as pd

from .base import BaseRecommender
from .item_based_knn import ItemBasedKNNRecommender
from .bm25_content import BM25ContentRecommender

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

FEATURE_NAMES = [
    "collab_score", "content_score", "collab_rank", "content_rank",
    "item_popularity", "in_both_lists",
]


def _ranks_of(scores: Dict) -> Dict:
    """item_id -> 0-based rank (0 = best). Same logic as the
    identically-named helper function in hybrid_cold_start.py."""
    ordered = sorted(scores, key=lambda item: scores[item], reverse=True)
    return {item: rank for rank, item in enumerate(ordered)}


def _build_feature_rows(candidate_items, collab_scores: Dict, content_scores: Dict,
                         collab_ranks: Dict, content_ranks: Dict, item_pop: Dict,
                         n_candidates: int) -> np.ndarray:
    rows = []
    for item in candidate_items:
        collab_score = collab_scores.get(item, 0.0)
        content_score = content_scores.get(item, 0.0)
        # If not present in the candidate list at all, assign the "worst possible rank" (n_candidates)
        collab_rank = collab_ranks.get(item, n_candidates)
        content_rank = content_ranks.get(item, n_candidates)
        pop = item_pop.get(item, 0)
        in_both = 1.0 if (item in collab_scores and item in content_scores) else 0.0
        rows.append([collab_score, content_score, collab_rank, content_rank, pop, in_both])
    return np.array(rows, dtype=np.float64)


class TwoStageReranker(BaseRecommender):
    def __init__(
        self,
        n_neighbors: int = 80,
        weights: Dict[str, float] = None,
        n_candidates: int = 50,
        inner_test_ratio: float = 0.2,
        num_boost_round: int = 100,
        lgbm_params: Dict = None,
        random_state: int = 42,
        exclude_features: List[str] = None,
    ):
        """
        n_candidates: candidates+scores requested from each sub-model; sets
            the recall ceiling (items outside this pool can never be recommended).
        inner_test_ratio: portion of train_df held out as the label source
            for training the reranker.
        exclude_features: feature names to drop from FEATURE_NAMES, for
            ablation testing (e.g. ["item_popularity"]).
        """
        if lgb is None:
            raise ImportError("lightgbm is not installed. Install it with 'pip install lightgbm'.")

        self.n_neighbors = n_neighbors
        self.weights = weights or {"click": 1.0, "purchase": 5.0}
        self.n_candidates = n_candidates
        self.inner_test_ratio = inner_test_ratio
        self.num_boost_round = num_boost_round
        self.lgbm_params = lgbm_params or {}
        self.random_state = random_state

        self.exclude_features = exclude_features or []
        unknown = set(self.exclude_features) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(
                f"Unknown exclude_features: {unknown}. Valid names: {FEATURE_NAMES}"
            )
        self.feature_names = [f for f in FEATURE_NAMES if f not in self.exclude_features]
        self._feature_idx = [FEATURE_NAMES.index(f) for f in self.feature_names]

        self._collab = None
        self._content = None
        self._item_pop: Dict = {}
        self.reranker = None
        self.feature_importance_: Dict = {}

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None,
            user_col: str = "client_id", item_col: str = "item_id",
            event_col: str = "event_type", time_col: str = "timestamp",
            **kwargs) -> None:
        if items_df is None:
            raise ValueError(
                "TwoStageReranker requires items_df for the BM25 sub-model "
                "(is --items-file set correctly in main.py?)."
            )

        # Imported here to avoid a circular import (global_temporal_split
        # is the SAME function used by main.py, from evaluation.py -- no
        # difference/special-casing in the split logic).
        from src.util.evaluation import global_temporal_split

        inner_train, inner_label = global_temporal_split(
            train_df, time_col=time_col, test_ratio=self.inner_test_ratio
        )
        print(f"  [two_stage_reranker] inner split: inner_train={len(inner_train)} rows, "
              f"inner_label (label source)={len(inner_label)} rows")

        # --- Stage 1 (inner): train the candidate generators on INNER TRAIN ---
        collab_inner = ItemBasedKNNRecommender(weights=self.weights, n_neighbors=self.n_neighbors)
        collab_inner.fit(inner_train, user_col=user_col, item_col=item_col)
        content_inner = BM25ContentRecommender(weights=self.weights, n_neighbors=self.n_neighbors)
        content_inner.fit(inner_train, items_df=items_df, user_col=user_col, item_col=item_col)

        item_pop_inner = inner_train.groupby(item_col).size().to_dict()

        # --- Build reranker training data (features + labels) ---
        user_true_items = inner_label.groupby(user_col)[item_col].apply(set).to_dict()
        all_rows = []
        all_labels = []

        for uid, true_items in user_true_items.items():
            collab_scores = dict(collab_inner.recommend_scores(uid, k=self.n_candidates))
            content_scores = dict(content_inner.recommend_scores(uid, k=self.n_candidates))
            candidate_items = set(collab_scores) | set(content_scores) | true_items

            collab_ranks = _ranks_of(collab_scores)
            content_ranks = _ranks_of(content_scores)

            X_user = _build_feature_rows(
                candidate_items, collab_scores, content_scores,
                collab_ranks, content_ranks, item_pop_inner, self.n_candidates,
            )
            y_user = np.array([1 if item in true_items else 0 for item in candidate_items])
            all_rows.append(X_user)
            all_labels.append(y_user)

        X = np.vstack(all_rows)[:, self._feature_idx]
        y = np.concatenate(all_labels)
        print(f"  [two_stage_reranker] reranker training set: {X.shape[0]} rows "
              f"({int(y.sum())} positive, {100 * y.mean():.2f}%)"
              + (f" -- EXCLUDED FEATURES: {self.exclude_features}" if self.exclude_features else ""))

        train_set = lgb.Dataset(X, label=y, feature_name=self.feature_names)
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "is_unbalance": True,  # very few positives (~1-2%), compensate for imbalance
            "seed": self.random_state,
            **self.lgbm_params,
        }
        self.reranker = lgb.train(params, train_set, num_boost_round=self.num_boost_round)
        self.feature_importance_ = dict(zip(self.feature_names, self.reranker.feature_importance()))
        print(f"  [two_stage_reranker] feature importance ranking: "
              f"{sorted(self.feature_importance_.items(), key=lambda x: -x[1])}")

        # --- SERVE models: retrain on the FULL train_df ---
        # (the reranker only saw the inner split, but the actual candidate
        # generation should be done as well as possible with ALL the data
        # we have)
        self._collab = ItemBasedKNNRecommender(weights=self.weights, n_neighbors=self.n_neighbors)
        self._collab.fit(train_df, user_col=user_col, item_col=item_col)
        self._content = BM25ContentRecommender(weights=self.weights, n_neighbors=self.n_neighbors)
        self._content.fit(train_df, items_df=items_df, user_col=user_col, item_col=item_col)
        self._item_pop = train_df.groupby(item_col).size().to_dict()

    # ------------------------------------------------------------------
    def recommend(self, user_id, k: int = 10) -> List:
        return [item for item, _ in self.recommend_scores(user_id, k=k)]

    def recommend_scores(self, user_id, k: int = 10) -> List:
        if self.reranker is None:
            raise RuntimeError("Model has not been fit yet.")

        collab_scores = dict(self._collab.recommend_scores(user_id, k=self.n_candidates))
        content_scores = dict(self._content.recommend_scores(user_id, k=self.n_candidates))
        candidate_items = list(set(collab_scores) | set(content_scores))

        if not candidate_items:
            return self._collab.recommend_scores(user_id, k=k)  # already falls back to popularity

        collab_ranks = _ranks_of(collab_scores)
        content_ranks = _ranks_of(content_scores)

        X = _build_feature_rows(
            candidate_items, collab_scores, content_scores,
            collab_ranks, content_ranks, self._item_pop, self.n_candidates,
        )[:, self._feature_idx]
        preds = self.reranker.predict(X)

        ranked = sorted(zip(candidate_items, preds), key=lambda x: x[1], reverse=True)
        return [(item, float(score)) for item, score in ranked[:k]]

    # ------------------------------------------------------------------
    def warm_cache(self, user_ids: list) -> None:
        """Delegates to the sub-models' own batch caches -- reranking itself
        is cheap, candidate generation is the real cost."""
        self._collab.warm_cache(user_ids)
        self._content.warm_cache(user_ids)
