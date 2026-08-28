"""
faiss_content.py
-------------------
Content-based model backed by a FAISS index (hashing-trick text vectors).
If the index already exists on disk, vectorization is skipped entirely --
the raw vectors are read back from the index itself. A small .meta.json
file stores the item_id order + n_hash_buckets alongside the index.

Usage:
    python main.py --model faiss_content --data-path ./data \
        --faiss-index-path ./data/item_index.faiss --k 10
"""
from __future__ import annotations
from typing import Dict, List
import json
import os
import re
import time
import numpy as np
import pandas as pd

from .base import BaseRecommender
from .popularity import PopularityRecommender

try:
    import faiss
except ImportError:
    faiss = None


_TOKEN_PATTERN = re.compile(r"[a-zçğıöşü0-9]+")


def _tokenize(text) -> List[str]:
    return _TOKEN_PATTERN.findall(str(text).lower())


def _hash_token(token: str, n_buckets: int) -> int:
    # Must be the EXACT SAME hash function as faiss_demo.py --
    # otherwise vector meanings become inconsistent when loading an old index.
    h = 2166136261
    for ch in token:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h % n_buckets


class FAISSContentRecommender(BaseRecommender):
    def __init__(
        self,
        n_hash_buckets: int = 256,
        weights: Dict[str, float] = None,
        index_path: str = "data/item_index.faiss",
        cache_k: int = 80,
    ):
        if faiss is None:
            raise ImportError("faiss is not installed. Install it with 'pip install faiss-cpu'.")

        self.n_hash_buckets = n_hash_buckets
        self.weights = weights or {"click": 1.0, "purchase": 5.0}
        self.index_path = index_path
        self.meta_path = index_path + ".meta.json"
        self.cache_k = cache_k

        self.index = None
        self.item_ids: List = []
        self.item_id_to_pos: Dict = {}
        self.item_vectors: np.ndarray = None  # (n_items, n_hash_buckets), retrieved back from FAISS
        self.user_history: Dict = {}
        self._fallback = PopularityRecommender(weights=self.weights)
        self._score_cache: Dict = {}

    # ------------------------------------------------------------------
    def _vectorize_and_build_index(self, items_df: pd.DataFrame, item_col: str, text_col: str) -> None:
        print(f"  [faiss_content] index not found ({self.index_path}) -- "
              f"vectorizing (this is a one-time cost, subsequent runs will "
              f"skip this step entirely)...")
        t0 = time.time()

        self.item_ids = items_df[item_col].tolist()
        self.item_id_to_pos = {iid: i for i, iid in enumerate(self.item_ids)}

        vectors = np.zeros((len(self.item_ids), self.n_hash_buckets), dtype=np.float32)
        for row_idx, text in enumerate(items_df[text_col]):
            for tok in _tokenize(text):
                vectors[row_idx, _hash_token(tok, self.n_hash_buckets)] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms
        self.item_vectors = vectors

        self.index = faiss.IndexFlatIP(self.n_hash_buckets)
        self.index.add(vectors)

        index_dir = os.path.dirname(self.index_path)
        if index_dir:
            os.makedirs(index_dir, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {"item_ids": self.item_ids, "n_hash_buckets": self.n_hash_buckets},
                f, ensure_ascii=False,
            )
        print(f"      -> {time.time() - t0:.1f}s, index saved: {self.index_path}")

    def _load_index(self) -> None:
        print(f"  [faiss_content] existing index found, SKIPPING RE-VECTORIZATION: "
              f"{self.index_path}")
        t0 = time.time()
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta.get("n_hash_buckets") != self.n_hash_buckets:
            raise ValueError(
                f"The saved index has dimension {meta.get('n_hash_buckets')} but "
                f"n_hash_buckets={self.n_hash_buckets} is currently requested -- mismatch. "
                f"Either set --n-hash-buckets to {meta.get('n_hash_buckets')}, or delete the "
                f"old index files ({self.index_path}, {self.meta_path}) and rebuild."
            )

        self.item_ids = meta["item_ids"]
        self.item_id_to_pos = {iid: i for i, iid in enumerate(self.item_ids)}
        # IndexFlatIP stores raw vectors, so they can be reconstructed
        # without re-running vectorization.
        self.item_vectors = self.index.reconstruct_n(0, self.index.ntotal)
        print(f"      -> {time.time() - t0:.4f}s -- vectorization step SKIPPED "
              f"({self.index.ntotal} items)")

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None,
            user_col: str = "client_id", item_col: str = "item_id",
            event_col: str = "event_type", text_col: str = "item_id_aciklama",
            **kwargs) -> None:
        if items_df is None:
            raise ValueError("FAISSContentRecommender requires items_df.")

        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self._load_index()
        else:
            self._vectorize_and_build_index(items_df, item_col, text_col)

        # User history and fallback are refreshed every fit() call regardless
        # of index caching (cheap, and train_df may differ between runs).
        train_df = train_df.copy()
        train_df["_w"] = train_df[event_col].map(self.weights).fillna(0.0)
        train_df = train_df[train_df["_w"] > 0]
        self.user_history = (
            train_df.groupby(user_col)
            .apply(lambda g: dict(zip(g[item_col], g["_w"])), include_groups=False)
            .to_dict()
        )
        self._fallback.fit(train_df, item_col=item_col, event_col=event_col)
        self._score_cache = {}

    # ------------------------------------------------------------------
    def _build_profile_vector(self, history: Dict) -> np.ndarray:
        vec = np.zeros(self.n_hash_buckets, dtype=np.float32)
        total_w = 0.0
        for item_id, w in history.items():
            pos = self.item_id_to_pos.get(item_id)
            if pos is None:
                continue
            vec += self.item_vectors[pos] * w
            total_w += w
        if total_w == 0:
            return None
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def recommend(self, user_id, k: int = 10) -> List:
        return [item for item, _ in self.recommend_scores(user_id, k=k)]

    def recommend_scores(self, user_id, k: int = 10) -> List:
        if self.index is None:
            raise RuntimeError("Model has not been fit yet.")

        cached = self._score_cache.get(user_id)
        if cached is not None:
            return cached[:k]

        history = self.user_history.get(user_id)
        if not history:
            return self._fallback.recommend_scores(user_id, k=k)

        profile = self._build_profile_vector(history)
        if profile is None:
            return self._fallback.recommend_scores(user_id, k=k)

        query_k = min(k + len(history), self.index.ntotal)
        distances, positions = self.index.search(profile.reshape(1, -1), query_k)

        recs = []
        for pos, score in zip(positions[0], distances[0]):
            if pos < 0:
                continue
            item_id = self.item_ids[pos]
            if item_id in history:
                continue
            recs.append((item_id, float(score)))
            if len(recs) >= k:
                break

        if not recs:
            return self._fallback.recommend_scores(user_id, k=k)
        return recs

    # ------------------------------------------------------------------
    def warm_cache(self, user_ids: list, chunk_size: int = 20_000) -> None:
        """FAISS's own strength: index.search() already supports BATCH
        queries (multiple query vectors in a single call). Same chunked
        pattern as content_common.py, but using FAISS instead of sklearn
        kNN -- expected to be faster."""
        if self.index is None:
            raise RuntimeError("Model has not been fit yet.")

        to_compute = [
            uid for uid in user_ids
            if uid in self.user_history and uid not in self._score_cache
        ]
        if not to_compute:
            return

        n_chunks = (len(to_compute) + chunk_size - 1) // chunk_size
        overall_start = time.time()
        processed = 0

        for chunk_idx in range(n_chunks):
            chunk_ids = to_compute[chunk_idx * chunk_size: (chunk_idx + 1) * chunk_size]
            chunk_start = time.time()

            profile_rows = []
            row_ids = []
            row_hist_lens = []
            for uid in chunk_ids:
                history = self.user_history[uid]
                profile = self._build_profile_vector(history)
                if profile is None:
                    continue
                profile_rows.append(profile)
                row_ids.append(uid)
                row_hist_lens.append(len(history))

            if not profile_rows:
                processed += len(chunk_ids)
                continue

            batch_matrix = np.vstack(profile_rows)
            query_k = min(self.cache_k + max(row_hist_lens), self.index.ntotal)
            distances, positions = self.index.search(batch_matrix, query_k)

            for row_pos, uid in enumerate(row_ids):
                history = self.user_history[uid]
                recs = []
                for pos, score in zip(positions[row_pos], distances[row_pos]):
                    if pos < 0:
                        continue
                    item_id = self.item_ids[pos]
                    if item_id in history:
                        continue
                    recs.append((item_id, float(score)))
                    if len(recs) >= self.cache_k:
                        break
                self._score_cache[uid] = recs

            processed += len(chunk_ids)
            chunk_elapsed = time.time() - chunk_start
            total_elapsed = time.time() - overall_start
            avg_per_user = total_elapsed / processed
            remaining = avg_per_user * (len(to_compute) - processed)
            print(
                f"  [faiss_content warm_cache] chunk {chunk_idx + 1}/{n_chunks} "
                f"({processed:,}/{len(to_compute):,} users) -- "
                f"this chunk: {chunk_elapsed:.1f}s, total elapsed: {total_elapsed:.1f}s, "
                f"estimated remaining: {remaining:.1f}s (~{remaining / 60:.1f} min)",
                flush=True,
            )
