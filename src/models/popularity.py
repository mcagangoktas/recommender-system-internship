"""Non-personalized baseline: recommends the globally most popular items."""

import pandas as pd
from .base import BaseRecommender

class PopularityRecommender(BaseRecommender):
    """Recommends the same globally most-popular items to every user.

    Popularity is computed as the weighted sum of event counts per item
    (see `weights`), and serves as the baseline that all other models
    are compared against.
    """

    def __init__(self, weights=None):
        self.weights = weights or {'click':1, 'purchase':5}
        self.ranked_items = []
        self._scores = {}

    def fit(self, train_df, item_col='item_id', event_col='event_type', **kwargs):
        scored = train_df.copy()
        scored['w'] = scored[event_col].map(self.weights).fillna(0)
        popularity = scored.groupby(item_col)['w'].sum().sort_values(ascending=False)
        self.ranked_items = popularity.index.tolist()
        self._scores = popularity.to_dict()

    def recommend(self, user_id, k=10):
        return self.ranked_items[:k]

    def recommend_scores(self, user_id, k=10):
        """Same as `recommend`, but also returns each item's popularity score."""
        return [(item, self._scores[item]) for item in self.ranked_items[:k]]
