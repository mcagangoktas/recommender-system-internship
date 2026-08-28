"""
embedding_hybrid.py
---------------------
PyTorch implementation of feature-level hybrid recommendation (in place
of LightFM, which fails to build on Python 3.12+).

    item_embedding(i) = id_embedding(i) + content_projection(content_features(i))

For an item with no interactions in train (item cold-start), id_embedding
stays near-zero, but content_projection still produces a meaningful
embedding from the item's text features -- giving cold items a signal.

Trained with BPR loss: loss = -log(sigmoid(score_pos - score_neg))
"""
from __future__ import annotations
from typing import Dict, List
import re
import time
import numpy as np
import pandas as pd

from .base import BaseRecommender
from .popularity import PopularityRecommender

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


_TOKEN_PATTERN = re.compile(r"[a-zçğıöşü0-9]+")


def _tokenize(text) -> List[str]:
    return _TOKEN_PATTERN.findall(str(text).lower())


def _hash_token(token: str, n_buckets: int) -> int:
    # Python's built-in hash() is not consistent across processes (hash
    # randomization), so a fixed/reproducible hash is used instead.
    h = 2166136261
    for ch in token:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h % n_buckets


if nn is not None:
    class _HybridEmbeddingNet(nn.Module):
        def __init__(self, n_users: int, n_items: int, embedding_dim: int,
                     content_dim: int, item_features: "torch.Tensor"):
            super().__init__()
            self.user_embedding = nn.Embedding(n_users, embedding_dim)
            self.item_id_embedding = nn.Embedding(n_items, embedding_dim)
            self.user_bias = nn.Embedding(n_users, 1)
            self.item_bias = nn.Embedding(n_items, 1)
            self.content_projection = nn.Linear(content_dim, embedding_dim, bias=False)

            # item_features is NOT trained (fixed input), hence buffer.
            self.register_buffer("item_features", item_features)

            nn.init.normal_(self.user_embedding.weight, std=0.05)
            nn.init.normal_(self.item_id_embedding.weight, std=0.05)
            nn.init.zeros_(self.user_bias.weight)
            nn.init.zeros_(self.item_bias.weight)
            nn.init.normal_(self.content_projection.weight, std=0.05)

        def all_item_embeddings(self) -> "torch.Tensor":
            """(n_items, embedding_dim) -- sum of the id part + content part."""
            return self.item_id_embedding.weight + self.content_projection(self.item_features)

        def forward(self, user_idx: "torch.Tensor", item_idx: "torch.Tensor") -> "torch.Tensor":
            item_emb = self.all_item_embeddings()[item_idx]
            user_emb = self.user_embedding(user_idx)
            scores = (
                (user_emb * item_emb).sum(dim=-1)
                + self.item_bias(item_idx).squeeze(-1)
                + self.user_bias(user_idx).squeeze(-1)
            )
            return scores
else:
    _HybridEmbeddingNet = None


class EmbeddingHybridRecommender(BaseRecommender):
    def __init__(
        self,
        embedding_dim: int = 64,
        n_hash_buckets: int = 512,
        epochs: int = 15,
        batch_size: int = 4096,
        learning_rate: float = 0.01,
        weight_decay: float = 1e-6,
        weights: Dict[str, float] = None,
        cache_k: int = 80,
        random_state: int = 42,
        device: str = None,
        negative_sampling: str = "popularity",
        popularity_alpha: float = 0.75,
    ):
        """
        n_hash_buckets: item text is reduced to a fixed-size vector via
            feature hashing (constant memory regardless of catalog size).
        negative_sampling: "uniform" or "popularity" (default). Popularity-
            weighted negatives force the model to learn real discriminative
            power instead of trivially separating obviously-unpopular
            random negatives.
        popularity_alpha: smooths the popularity distribution (0.75 =
            word2vec convention; 1.0 = raw popularity, 0.0 = uniform).
        """
        if torch is None:
            raise ImportError("torch is not installed. Install it with 'pip install torch'.")

        self.embedding_dim = embedding_dim
        self.n_hash_buckets = n_hash_buckets
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.weights = weights or {"click": 1.0, "purchase": 5.0}
        self.cache_k = cache_k
        self.random_state = random_state
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if negative_sampling not in ("uniform", "popularity"):
            raise ValueError(f"negative_sampling must be 'uniform' or 'popularity': {negative_sampling}")
        self.negative_sampling = negative_sampling
        self.popularity_alpha = popularity_alpha

        self.net = None
        self.user_id_map: Dict = {}
        self.item_id_map: Dict = {}
        self.item_id_reverse: Dict = {}
        self.n_users = 0
        self.n_items = 0
        self.user_seen: Dict = {}
        self._fallback = PopularityRecommender(weights=self.weights)
        self._score_cache: Dict = {}

    # ------------------------------------------------------------------
    def _build_item_feature_matrix(self, items_df: pd.DataFrame, item_col: str, text_col: str,
                                    item_order: List) -> "torch.Tensor":
        item_id_to_row = {}
        for _, row in items_df[[item_col, text_col]].iterrows():
            vec = np.zeros(self.n_hash_buckets, dtype=np.float32)
            for tok in _tokenize(row[text_col]):
                vec[_hash_token(tok, self.n_hash_buckets)] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            item_id_to_row[row[item_col]] = vec

        matrix = np.stack([
            item_id_to_row.get(item_id, np.zeros(self.n_hash_buckets, dtype=np.float32))
            for item_id in item_order
        ])
        return torch.tensor(matrix, dtype=torch.float32)

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None,
            user_col: str = "client_id", item_col: str = "item_id",
            event_col: str = "event_type", text_col: str = "item_id_aciklama",
            **kwargs) -> None:
        if items_df is None:
            raise ValueError(
                "EmbeddingHybridRecommender requires items_df for content features "
                "(is --items-file set correctly in main.py?)."
            )

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        train_df = train_df.copy()
        train_df["_w"] = train_df[event_col].map(self.weights).fillna(0.0)
        train_df = train_df[train_df["_w"] > 0]

        all_users = train_df[user_col].unique().tolist()
        # Full catalog (including items never seen in train), so cold
        # items still get a row and a content-based embedding.
        all_items = items_df[item_col].unique().tolist()

        self.user_id_map = {u: i for i, u in enumerate(all_users)}
        self.item_id_map = {it: i for i, it in enumerate(all_items)}
        self.item_id_reverse = {i: it for it, i in self.item_id_map.items()}
        self.n_users = len(all_users)
        self.n_items = len(all_items)

        item_features = self._build_item_feature_matrix(items_df, item_col, text_col, all_items)
        item_features = item_features.to(self.device)

        self.net = _HybridEmbeddingNet(
            n_users=self.n_users, n_items=self.n_items,
            embedding_dim=self.embedding_dim, content_dim=self.n_hash_buckets,
            item_features=item_features,
        ).to(self.device)

        user_idx = train_df[user_col].map(self.user_id_map).to_numpy()
        item_idx = train_df[item_col].map(self.item_id_map).to_numpy()
        pair_weight = train_df["_w"].to_numpy(dtype=np.float32)

        pos_user = torch.tensor(user_idx, dtype=torch.long, device=self.device)
        pos_item = torch.tensor(item_idx, dtype=torch.long, device=self.device)
        pos_weight = torch.tensor(pair_weight, dtype=torch.float32, device=self.device)

        # Negative sampling distribution, smoothed by popularity_alpha.
        # Cold items get a small epsilon probability so they aren't fully
        # excluded from the negative pool.
        item_pop = np.zeros(self.n_items, dtype=np.float64)
        for iid, w in zip(item_idx, pair_weight):
            item_pop[iid] += w
        if self.negative_sampling == "popularity":
            neg_sampling_weights = np.power(item_pop + 1e-6, self.popularity_alpha)
        else:
            neg_sampling_weights = np.ones(self.n_items, dtype=np.float64)
        neg_sampling_probs = torch.tensor(neg_sampling_weights, dtype=torch.float32, device=self.device)

        n_pairs = pos_user.shape[0]
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay)

        self.net.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n_pairs, device=self.device)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_pairs, self.batch_size):
                batch_idx = perm[start:start + self.batch_size]
                u_batch = pos_user[batch_idx]
                i_pos_batch = pos_item[batch_idx]
                w_batch = pos_weight[batch_idx]
                # Sample negatives from the popularity distribution (with replacement).
                i_neg_batch = torch.multinomial(
                    neg_sampling_probs, batch_idx.shape[0], replacement=True
                )

                pos_scores = self.net(u_batch, i_pos_batch)
                neg_scores = self.net(u_batch, i_neg_batch)

                # Weighted BPR: purchases weigh more than clicks in the loss.
                loss = -torch.nn.functional.logsigmoid(pos_scores - neg_scores)
                loss = (loss * w_batch).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1
            print(f"  [embedding_hybrid] epoch {epoch + 1}/{self.epochs} -- "
                  f"average BPR loss: {epoch_loss / max(n_batches, 1):.4f}")

        self.net.eval()
        self.user_seen = train_df.groupby(user_col)[item_col].apply(set).to_dict()
        self._fallback.fit(train_df, item_col=item_col, event_col=event_col)

    # ------------------------------------------------------------------
    def recommend(self, user_id, k: int = 10) -> List:
        return [item for item, _ in self.recommend_scores(user_id, k=k)]

    def recommend_scores(self, user_id, k: int = 10) -> List:
        if self.net is None:
            raise RuntimeError("Model has not been fit yet.")

        cached = self._score_cache.get(user_id)
        if cached is not None:
            return cached[:k]

        if user_id not in self.user_id_map:
            return self._fallback.recommend_scores(user_id, k=k)

        u_idx = self.user_id_map[user_id]
        with torch.no_grad():
            item_emb = self.net.all_item_embeddings()
            user_vec = self.net.user_embedding.weight[u_idx]
            scores = item_emb @ user_vec + self.net.item_bias.weight.squeeze(-1) + \
                self.net.user_bias.weight[u_idx]
            scores = scores.cpu().numpy()

        seen = self.user_seen.get(user_id, set())
        ranked_idx = np.argsort(-scores)

        recs = []
        for idx in ranked_idx:
            item_id = self.item_id_reverse[int(idx)]
            if item_id in seen:
                continue
            recs.append((item_id, float(scores[idx])))
            if len(recs) >= k:
                break

        if not recs:
            return self._fallback.recommend_scores(user_id, k=k)
        return recs

    # ------------------------------------------------------------------
    def warm_cache(self, user_ids: list, chunk_size: int = 20_000) -> None:
        """Computes all item embeddings once, then scores users in chunks
        via matrix multiplication (same pattern as content_common.py)."""
        if self.net is None:
            raise RuntimeError("Model has not been fit yet.")

        to_compute = [
            uid for uid in user_ids
            if uid in self.user_id_map and uid not in self._score_cache
        ]
        if not to_compute:
            return

        with torch.no_grad():
            item_emb = self.net.all_item_embeddings()  # (n_items, dim) -- compute once
            item_bias = self.net.item_bias.weight.squeeze(-1)  # (n_items,)

        n_chunks = (len(to_compute) + chunk_size - 1) // chunk_size
        overall_start = time.time()
        processed = 0

        for chunk_idx in range(n_chunks):
            chunk_ids = to_compute[chunk_idx * chunk_size: (chunk_idx + 1) * chunk_size]
            chunk_start = time.time()

            u_idx = torch.tensor([self.user_id_map[uid] for uid in chunk_ids],
                                  dtype=torch.long, device=self.device)
            with torch.no_grad():
                user_emb = self.net.user_embedding.weight[u_idx]  # (chunk, dim)
                user_bias = self.net.user_bias.weight[u_idx].squeeze(-1)  # (chunk,)
                scores = user_emb @ item_emb.T  # (chunk, n_items)
                scores += item_bias.unsqueeze(0)
                scores += user_bias.unsqueeze(1)
                scores = scores.cpu().numpy()

            for row_pos, uid in enumerate(chunk_ids):
                row_scores = scores[row_pos]
                seen = self.user_seen.get(uid, set())
                take_n = min(self.cache_k + len(seen), self.n_items)
                top_idx = np.argpartition(-row_scores, take_n - 1)[:take_n]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]

                recs = []
                for idx in top_idx:
                    item_id = self.item_id_reverse[int(idx)]
                    if item_id in seen:
                        continue
                    recs.append((item_id, float(row_scores[idx])))
                    if len(recs) >= self.cache_k:
                        break
                self._score_cache[uid] = recs

            processed += len(chunk_ids)
            chunk_elapsed = time.time() - chunk_start
            total_elapsed = time.time() - overall_start
            avg_per_user = total_elapsed / processed
            remaining = avg_per_user * (len(to_compute) - processed)
            print(
                f"  [embedding_hybrid warm_cache] chunk {chunk_idx + 1}/{n_chunks} "
                f"({processed:,}/{len(to_compute):,} users) -- "
                f"this chunk: {chunk_elapsed:.1f}s, total elapsed: {total_elapsed:.1f}s, "
                f"estimated remaining: {remaining:.1f}s (~{remaining / 60:.1f} min)",
                flush=True,
            )
