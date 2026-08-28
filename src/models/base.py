"""Abstract base class that all recommender models implement.

Defines the common interface (`fit`/`recommend`/`save`/`load`) so that
new models can be added to `MODEL_REGISTRY` in main.py without changing
any existing code.
"""

from abc import ABC, abstractmethod
import joblib

class BaseRecommender(ABC):
    """Common interface for all recommender models in this project."""

    @abstractmethod
    def fit(self, train_df, **kwargs):
        """Fit the model on training interaction data.

        Args:
            train_df (pd.DataFrame): Training events (e.g. columns
                like client_id, item_id, event_type).
            **kwargs: Model-specific extras (e.g. items_df for
                content-based models).
        """
        raise NotImplementedError

    @abstractmethod
    def recommend(self, user_id, k=10):
        """Return the top-k recommended item ids for a user.

        Args:
            user_id: The user/client id to recommend for.
            k (int): Number of items to return.

        Returns:
            list: Recommended item ids, ranked best-first.
        """
        raise NotImplementedError

    def warm_cache(self, user_ids):
        """Optionally precompute/cache anything needed before evaluation.

        Default is a no-op; models that benefit from batch precomputation
        (e.g. content-based models) override this.
        """
        pass

    def save(self, path):
        """Serialize the fitted model to disk via joblib."""
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        """Load a previously saved model from disk via joblib."""
        return joblib.load(path)
