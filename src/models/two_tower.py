"""
two_tower.py
-------------
Two-Tower architecture: separate user and item towers (each a small MLP,
no shared weights -- unlike a Siamese network) that project into a
shared embedding space compared via cosine similarity.

    User Tower: user ID embedding -> Linear -> ReLU -> Linear
    Item Tower: content features (+ item ID embedding) -> Linear -> ReLU -> Linear
    score(u, i) = cosine_similarity(user_tower(u), item_tower(i))

Trained with BPR loss, same philosophy as embedding_hybrid.py.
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
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None


_TOKEN_PATTERN = re.compile(r"[a-zçğıöşü0-9]+")


def _tokenize(text) -> List[str]:
    return _TOKEN_PATTERN.findall(str(text).lower())


def _hash_token(token: str, n_buckets: int) -> int:
    h = 2166136261
    for ch in token:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h % n_buckets


if nn is not None:
    class _UserTower(nn.Module):
        """User tower: ID embedding -> MLP."""
        def __init__(self, n_users: int, id_dim: int, hidden_dim: int, out_dim: int):
            super().__init__()
            self.id_embedding = nn.Embedding(n_users, id_dim)
            self.net = nn.Sequential(
                nn.Linear(id_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, out_dim),
            )
            nn.init.normal_(self.id_embedding.weight, std=0.05)

        def forward(self, user_idx: "torch.Tensor") -> "torch.Tensor":
            return self.net(self.id_embedding(user_idx))

    class _ItemTower(nn.Module):
        """Item tower: content feature vector (+ id embedding) -> MLP.
        Cold items still get a meaningful embedding via the content part."""
        def __init__(self, n_items: int, id_dim: int, content_dim: int,
                     hidden_dim: int, out_dim: int, item_features: "torch.Tensor"):
            super().__init__()
            self.id_embedding = nn.Embedding(n_items, id_dim)
            self.register_buffer("item_features", item_features)
            self.net = nn.Sequential(
                nn.Linear(id_dim + content_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, out_dim),
            )
            nn.init.normal_(self.id_embedding.weight, std=0.05)

        def all_item_inputs(self) -> "torch.Tensor":
            return torch.cat([self.id_embedding.weight, self.item_features], dim=-1)

        def forward_all(self) -> "torch.Tensor":
            """Embedding for all items, computed once (not per user)."""
            return self.net(self.all_item_inputs())
else:
    _UserTower = None
    _ItemTower = None


class TwoTowerRecommender(BaseRecommender):
    def __init__(
        self,
        id_dim: int = 32,
        hidden_dim: int = 64,
        output_dim: int = 32,
        n_hash_buckets: int = 256,
        epochs: int = 15,
        batch_size: int = 4096,
        learning_rate: float = 0.01,
        weight_decay: float = 1e-6,
        weights: Dict[str, float] = None,
        popularity_alpha: float = 0.75,
        cache_k: int = 80,
        random_state: int = 42,
        device: str = None,
        negative_sampling: str = "popularity",
        in_batch_temperature: float = 0.05,
    ):
        """
        id_dim / hidden_dim / output_dim: tower input / hidden / output
            dimensions (both towers must share the same output_dim).
        n_hash_buckets: hashing-trick dimension for content features.
        negative_sampling: "popularity" (BPR pairwise loss, one sampled
            negative per positive) or "in_batch" (other users' positives
            in the same batch used as free negatives; softmax/cross-entropy
            loss with a logQ correction for popularity bias -- see
            "Sampling-Bias-Corrected Neural Modeling", Yi et al. 2019).
            Known limitation: in-batch false negatives are not corrected
            for (a common accepted approximation in practice).
        in_batch_temperature: softmax temperature for negative_sampling="in_batch".
        """
        if torch is None:
            raise ImportError("torch is not installed. Install it with 'pip install torch'.")
        if negative_sampling not in ("popularity", "in_batch"):
            raise ValueError(f"Unknown negative_sampling: {negative_sampling!r} "
                              f"(valid: 'popularity', 'in_batch')")

        self.id_dim = id_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_hash_buckets = n_hash_buckets
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.weights = weights or {"click": 1.0, "purchase": 5.0}
        self.popularity_alpha = popularity_alpha
        self.cache_k = cache_k
        self.random_state = random_state
        self.negative_sampling = negative_sampling
        self.in_batch_temperature = in_batch_temperature
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.user_tower = None
        self.item_tower = None
        self.user_id_map: Dict = {}
        self.item_id_map: Dict = {}
        self.item_id_reverse: Dict = {}
        self.n_users = 0
        self.n_items = 0
        self.user_seen: Dict = {}
        self._fallback = PopularityRecommender(weights=self.weights)
        self._score_cache: Dict = {}

    def _build_item_feature_matrix(self, items_df, item_col, text_col, item_order):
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
            item_id_to_row.get(iid, np.zeros(self.n_hash_buckets, dtype=np.float32))
            for iid in item_order
        ])
        return torch.tensor(matrix, dtype=torch.float32)

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame = None,
            user_col: str = "client_id", item_col: str = "item_id",
            event_col: str = "event_type", text_col: str = "item_id_aciklama",
            **kwargs) -> None:
        if items_df is None:
            raise ValueError("TwoTowerRecommender requires items_df for content features.")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        train_df = train_df.copy()
        train_df["_w"] = train_df[event_col].map(self.weights).fillna(0.0)
        train_df = train_df[train_df["_w"] > 0]

        all_users = train_df[user_col].unique().tolist()
        all_items = items_df[item_col].unique().tolist()  # includes cold items

        self.user_id_map = {u: i for i, u in enumerate(all_users)}
        self.item_id_map = {it: i for i, it in enumerate(all_items)}
        self.item_id_reverse = {i: it for it, i in self.item_id_map.items()}
        self.n_users = len(all_users)
        self.n_items = len(all_items)

        item_features = self._build_item_feature_matrix(items_df, item_col, text_col, all_items)
        item_features = item_features.to(self.device)

        self.user_tower = _UserTower(
            self.n_users, self.id_dim, self.hidden_dim, self.output_dim
        ).to(self.device)
        self.item_tower = _ItemTower(
            self.n_items, self.id_dim, self.n_hash_buckets, self.hidden_dim,
            self.output_dim, item_features,
        ).to(self.device)

        user_idx = train_df[user_col].map(self.user_id_map).to_numpy()
        item_idx = train_df[item_col].map(self.item_id_map).to_numpy()
        pair_weight = train_df["_w"].to_numpy(dtype=np.float32)

        pos_user = torch.tensor(user_idx, dtype=torch.long, device=self.device)
        pos_item = torch.tensor(item_idx, dtype=torch.long, device=self.device)
        pos_weight = torch.tensor(pair_weight, dtype=torch.float32, device=self.device)

        item_pop = np.zeros(self.n_items, dtype=np.float64)
        for iid, w in zip(item_idx, pair_weight):
            item_pop[iid] += w
        neg_sampling_weights = np.power(item_pop + 1e-6, self.popularity_alpha)
        neg_sampling_probs = torch.tensor(neg_sampling_weights, dtype=torch.float32, device=self.device)

        # logQ correction for in_batch mode: subtracts the item's log
        # popularity from the score so the model doesn't have to learn
        # this bias itself.
        item_pop_prob = item_pop / item_pop.sum()
        log_q = torch.tensor(np.log(item_pop_prob + 1e-12), dtype=torch.float32, device=self.device)

        n_pairs = pos_user.shape[0]
        params = list(self.user_tower.parameters()) + list(self.item_tower.parameters())
        optimizer = torch.optim.Adam(params, lr=self.learning_rate, weight_decay=self.weight_decay)

        self.user_tower.train()
        self.item_tower.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n_pairs, device=self.device)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_pairs, self.batch_size):
                batch_idx = perm[start:start + self.batch_size]
                u_batch = pos_user[batch_idx]
                i_pos_batch = pos_item[batch_idx]
                w_batch = pos_weight[batch_idx]

                user_emb = self.user_tower(u_batch)
                user_emb_n = F.normalize(user_emb, dim=-1)
                all_item_inputs = self.item_tower.all_item_inputs()
                item_pos_emb = self.item_tower.net(all_item_inputs[i_pos_batch])
                item_pos_emb_n = F.normalize(item_pos_emb, dim=-1)

                if self.negative_sampling == "popularity":
                    i_neg_batch = torch.multinomial(
                        neg_sampling_probs, batch_idx.shape[0], replacement=True
                    )
                    item_neg_emb_n = F.normalize(
                        self.item_tower.net(all_item_inputs[i_neg_batch]), dim=-1
                    )
                    pos_scores = (user_emb_n * item_pos_emb_n).sum(-1)
                    neg_scores = (user_emb_n * item_neg_emb_n).sum(-1)
                    loss = -F.logsigmoid(pos_scores - neg_scores)
                    loss = (loss * w_batch).mean()
                else:  # "in_batch"
                    # B x B score matrix; diagonal = true positive, off-diagonal = in-batch negatives.
                    logits = (user_emb_n @ item_pos_emb_n.T) / self.in_batch_temperature
                    logits = logits - log_q[i_pos_batch].unsqueeze(0)  # each COLUMN is corrected by its own item
                    targets = torch.arange(batch_idx.shape[0], device=self.device)
                    loss_per_row = F.cross_entropy(logits, targets, reduction="none")
                    loss = (loss_per_row * w_batch).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1
            print(f"  [two_tower] epoch {epoch + 1}/{self.epochs} -- "
                  f"average BPR loss: {epoch_loss / max(n_batches, 1):.4f}")

        self.user_tower.eval()
        self.item_tower.eval()
        self.user_seen = train_df.groupby(user_col)[item_col].apply(set).to_dict()
        self._fallback.fit(train_df, item_col=item_col, event_col=event_col)

    # ------------------------------------------------------------------
    def recommend(self, user_id, k: int = 10) -> List:
        return [item for item, _ in self.recommend_scores(user_id, k=k)]

    def recommend_scores(self, user_id, k: int = 10) -> List:
        if self.user_tower is None:
            raise RuntimeError("Model has not been fit yet.")

        cached = self._score_cache.get(user_id)
        if cached is not None:
            return cached[:k]

        if user_id not in self.user_id_map:
            return self._fallback.recommend_scores(user_id, k=k)

        u_idx = self.user_id_map[user_id]
        with torch.no_grad():
            user_emb = F.normalize(
                self.user_tower(torch.tensor([u_idx], device=self.device)), dim=-1
            )
            item_emb = F.normalize(self.item_tower.forward_all(), dim=-1)
            scores = (item_emb @ user_emb.squeeze(0)).cpu().numpy()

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
        """Runs the item tower once, then scores users in chunks via
        matrix multiplication (same pattern as content_common.py)."""
        if self.user_tower is None:
            raise RuntimeError("Model has not been fit yet.")

        to_compute = [
            uid for uid in user_ids
            if uid in self.user_id_map and uid not in self._score_cache
        ]
        if not to_compute:
            return

        with torch.no_grad():
            item_emb = F.normalize(self.item_tower.forward_all(), dim=-1)

        n_chunks = (len(to_compute) + chunk_size - 1) // chunk_size
        overall_start = time.time()
        processed = 0

        for chunk_idx in range(n_chunks):
            chunk_ids = to_compute[chunk_idx * chunk_size: (chunk_idx + 1) * chunk_size]
            chunk_start = time.time()

            u_idx = torch.tensor([self.user_id_map[uid] for uid in chunk_ids],
                                  dtype=torch.long, device=self.device)
            with torch.no_grad():
                user_emb = F.normalize(self.user_tower(u_idx), dim=-1)
                scores = (user_emb @ item_emb.T).cpu().numpy()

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
                f"  [two_tower warm_cache] chunk {chunk_idx + 1}/{n_chunks} "
                f"({processed:,}/{len(to_compute):,} users) -- "
                f"this chunk: {chunk_elapsed:.1f}s, total elapsed: {total_elapsed:.1f}s, "
                f"estimated remaining: {remaining:.1f}s (~{remaining / 60:.1f} min)",
                flush=True,
            )
