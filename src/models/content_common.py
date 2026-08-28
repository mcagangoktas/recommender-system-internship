"""
content_common.py
------------------
Shared infrastructure for content-based models (BM25, SBERT, BGE-M3):
user profile vector construction, chunked warm-cache, optional
FAISS-backed ANN search, and popularity fallback. Subclasses only need
to implement `build_item_vectors()`.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import json
import os
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD

from .base import BaseRecommender
from .popularity import PopularityRecommender

try:
    import faiss
except ImportError:
    faiss = None


class ContentKNNBase(BaseRecommender):
    def __init__(self, n_neighbors: int = 80, weights: Dict[str, float] = None,
                 use_purchase_only_with_click_boost: bool = True,
                 use_faiss: bool = False, faiss_index_path: str = None,
                 faiss_reduce_dim: int = 128):
        self.n_neighbors = n_neighbors
        self.weights = weights or {"click": 1.0, "purchase": 5.0}
        self.use_purchase_only_with_click_boost = use_purchase_only_with_click_boost

        if use_faiss and faiss is None:
            raise ImportError("use_faiss=True but 'faiss' is not installed. Install it with 'pip install faiss-cpu'.")
        if use_faiss and not faiss_index_path:
            raise ValueError("faiss_index_path is required when use_faiss=True.")
        self.use_faiss = use_faiss
        self.faiss_index_path = faiss_index_path
        self.faiss_meta_path = (faiss_index_path + ".meta.json") if faiss_index_path else None
        self.faiss_reduce_dim = faiss_reduce_dim
        self._faiss_index = None
        self._svd = None  # only populated if sparse->dense reduction was needed

        self.item_index: Dict = {}
        self.index_to_item: Dict = {}
        self._item_vectors = None
        self.user_history: Dict = {}
        self._fallback = PopularityRecommender(weights=self.weights)
        self._score_cache: Dict = {}

    def build_item_vectors(self, items_df: pd.DataFrame) -> Tuple[object, list]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # FAISS integration -- helper methods
    # ------------------------------------------------------------------
    def _faiss_cache_exists(self) -> bool:
        return os.path.exists(self.faiss_index_path) and os.path.exists(self.faiss_meta_path)

    def _prepare_dense_for_faiss(self, vectors) -> np.ndarray:
        if sparse.issparse(vectors):
            n_components = min(self.faiss_reduce_dim, vectors.shape[1] - 1, vectors.shape[0] - 1)
            print(f"  [content faiss] reducing sparse vector ({vectors.shape}) to "
                  f"{n_components} dimensions via TruncatedSVD (FAISS requires dense)...")
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            dense = self._svd.fit_transform(vectors).astype(np.float32)
        else:
            dense = np.asarray(vectors, dtype=np.float32)

        # L2-normalize -> inner product = cosine similarity (with IndexFlatIP)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        dense = dense / norms
        return dense

    def _build_and_save_faiss_index(self, dense_vectors: np.ndarray, item_ids: list) -> None:
        dim = dense_vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(dense_vectors)
        self._faiss_index = index

        index_dir = os.path.dirname(self.faiss_index_path)
        if index_dir:
            os.makedirs(index_dir, exist_ok=True)
        faiss.write_index(index, self.faiss_index_path)
        with open(self.faiss_meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {"item_ids": item_ids, "dim": dim, "model_class": type(self).__name__},
                f, ensure_ascii=False,
            )
        print(f"  [content faiss] index saved: {self.faiss_index_path} "
              f"({len(item_ids)} items, {dim} dimensions)")

    def _load_faiss_index(self) -> None:
        print(f"  [content faiss] existing index found, SKIPPING RE-VECTORIZATION/"
              f"RE-ENCODING: {self.faiss_index_path}")
        t0 = time.time()
        self._faiss_index = faiss.read_index(self.faiss_index_path)
        with open(self.faiss_meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta.get("model_class") != type(self).__name__:
            raise ValueError(
                f"The saved index was built by {meta.get('model_class')} but "
                f"{type(self).__name__} is currently being loaded -- the vector spaces may "
                f"not match. Either use the correct model class, or delete the old index files "
                f"({self.faiss_index_path}, {self.faiss_meta_path}) and rebuild."
            )

        item_ids = meta["item_ids"]
        self.item_index = {iid: i for i, iid in enumerate(item_ids)}
        self.index_to_item = {i: iid for iid, i in self.item_index.items()}
        self._item_vectors = self._faiss_index.reconstruct_n(0, self._faiss_index.ntotal)
        print(f"      -> {time.time() - t0:.4f}s -- vectorization/encoding step SKIPPED "
              f"({self._faiss_index.ntotal} items, {meta['dim']} dimensions)")

    def _ann_search(self, query_matrix: np.ndarray, n_neighbors: int):
        n_neighbors = min(n_neighbors, self._item_vectors.shape[0])
        if self.use_faiss:
            query_matrix = np.asarray(query_matrix, dtype=np.float32)
            if query_matrix.ndim == 1:
                query_matrix = query_matrix.reshape(1, -1)
            scores, indices = self._faiss_index.search(query_matrix, n_neighbors)
            return scores, indices
        else:
            distances, indices = self._nn_model.kneighbors(query_matrix, n_neighbors=n_neighbors)
            scores = 1.0 - distances
            return scores, indices

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None,
            user_col: str = "client_id", item_col: str = "item_id",
            event_col: str = "event_type", **kwargs) -> None:
        if items_df is None:
            raise ValueError(
                "Content-based models require item_information data. "
                "Make sure --items-file points to the correct file when running main.py."
            )

        if self.use_faiss and self._faiss_cache_exists():
            self._load_faiss_index()
        else:
            vectors, item_ids = self.build_item_vectors(items_df)
            self.item_index = {iid: i for i, iid in enumerate(item_ids)}
            self.index_to_item = {i: iid for iid, i in self.item_index.items()}

            if self.use_faiss:
                dense_vectors = self._prepare_dense_for_faiss(vectors)
                self._item_vectors = dense_vectors
                self._build_and_save_faiss_index(dense_vectors, item_ids)
            else:
                self._item_vectors = vectors
                self._nn_model = NearestNeighbors(metric="cosine", algorithm="brute")
                self._nn_model.fit(vectors)

        scored = train_df.copy()
        scored["w"] = scored[event_col].map(self.weights).fillna(0.0)

        if self.use_purchase_only_with_click_boost:
            purchase_w = self.weights.get("purchase", 1.0)
            click_w = self.weights.get("click", 1.0)

            purchased = scored[scored[event_col] == "purchase"]
            purchased_items_per_user = (
                purchased.groupby(user_col)[item_col].apply(set).to_dict()
            )
            clicked = scored[scored[event_col] == "click"]
            clicked_items_per_user = (
                clicked.groupby(user_col)[item_col].apply(set).to_dict()
            )

            self.user_history = {}
            for user, purchased_items in purchased_items_per_user.items():
                clicked_items = clicked_items_per_user.get(user, set())
                history = {}
                for item in purchased_items:
                    if item in clicked_items:
                        history[item] = purchase_w * click_w  # both click and purchase -> multiply
                    else:
                        history[item] = purchase_w  # purchase only
                self.user_history[user] = history
        else:
            self.user_history = (
                scored.groupby(user_col)
                .apply(lambda g: dict(zip(g[item_col], g["w"])), include_groups=False)
                .to_dict()
            )

        self._fallback.fit(train_df, item_col=item_col)

    def _build_profile_vector(self, history: Dict):
        profile_vector = None
        for item_id, weight in history.items():
            idx = self.item_index.get(item_id)
            if idx is None:
                continue
            weighted_vec = self._item_vectors[idx] * weight
            profile_vector = weighted_vec if profile_vector is None else profile_vector + weighted_vec
        return profile_vector

    def warm_cache(self, user_ids: list, chunk_size: int = 50_000) -> None:
        to_compute = [uid for uid in user_ids if uid not in self._score_cache]
        if not to_compute:
            return

        n_chunks = (len(to_compute) + chunk_size - 1) // chunk_size
        overall_start = time.time()
        processed = 0

        for chunk_idx in range(n_chunks):
            chunk_user_ids = to_compute[chunk_idx * chunk_size: (chunk_idx + 1) * chunk_size]
            chunk_start = time.time()

            profile_rows = []
            row_user_ids = []
            row_histories = []
            for uid in chunk_user_ids:
                history = self.user_history.get(uid)
                if not history:
                    continue
                pv = self._build_profile_vector(history)
                if pv is None:
                    continue
                profile_rows.append(pv)
                row_user_ids.append(uid)
                row_histories.append(history)

            if not profile_rows:
                processed += len(chunk_user_ids)
                continue

            if sparse.issparse(profile_rows[0]):
                batch_matrix = sparse.vstack(profile_rows)
            else:
                batch_matrix = np.vstack(
                    [r.reshape(1, -1) if r.ndim == 1 else r for r in profile_rows]
                )

            max_history_len = max(len(h) for h in row_histories)
            query_k = min(self.n_neighbors + max_history_len, self._item_vectors.shape[0])

            scores, neighbor_idxs = self._ann_search(batch_matrix, query_k)

            for row_pos, uid in enumerate(row_user_ids):
                history = row_histories[row_pos]
                recs = []
                for score, idx in zip(scores[row_pos], neighbor_idxs[row_pos]):
                    if idx < 0:
                        continue  # FAISS pads with -1 when there aren't enough results
                    item_id = self.index_to_item[idx]
                    if item_id in history:
                        continue
                    recs.append((item_id, float(score)))
                    if len(recs) >= self.n_neighbors:
                        break
                self._score_cache[uid] = recs

            processed += len(chunk_user_ids)
            chunk_elapsed = time.time() - chunk_start
            total_elapsed = time.time() - overall_start
            avg_per_user = total_elapsed / processed
            remaining = avg_per_user * (len(to_compute) - processed)
            print(
                f"  [content warm_cache] chunk {chunk_idx + 1}/{n_chunks} "
                f"({processed:,}/{len(to_compute):,} users) -- "
                f"this chunk: {chunk_elapsed:.1f}s, total elapsed: {total_elapsed:.1f}s, "
                f"estimated remaining: {remaining:.1f}s (~{remaining / 60:.1f} min)",
                flush=True,
            )

    def recommend(self, user_id, k: int = 10) -> List:
        return [item for item, _ in self.recommend_scores(user_id, k=k)]

    def recommend_scores(self, user_id, k: int = 10) -> List:
        cached = self._score_cache.get(user_id)
        if cached is not None and (len(cached) >= k or len(cached) < self.n_neighbors):
            return cached[:k]

        history = self.user_history.get(user_id)
        if not history:
            return self._fallback.recommend_scores(user_id, k=k)

        profile_vector = self._build_profile_vector(history)
        if profile_vector is None:
            return self._fallback.recommend_scores(user_id, k=k)

        if isinstance(profile_vector, np.ndarray) and profile_vector.ndim == 1:
            profile_vector = profile_vector.reshape(1, -1)

        query_k = min(k + len(history), self._item_vectors.shape[0])
        scores, neighbor_idxs = self._ann_search(profile_vector, query_k)

        recommendations = []
        for score, idx in zip(scores[0], neighbor_idxs[0]):
            if idx < 0:
                continue
            item_id = self.index_to_item[idx]
            if item_id in history:
                continue
            recommendations.append((item_id, float(score)))
            if len(recommendations) >= k:
                break

        if not recommendations:
            return self._fallback.recommend_scores(user_id, k=k)
        return recommendations
