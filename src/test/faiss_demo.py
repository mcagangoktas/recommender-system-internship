from __future__ import annotations
import argparse
import os
import time
import re

import numpy as np
import pandas as pd

try:
    import faiss
except ImportError:
    faiss = None

from src.util.data_loading import load_item_data


_TOKEN_PATTERN = re.compile(r"[a-zçğıöşü0-9]+")


def _tokenize(text) -> list:
    return _TOKEN_PATTERN.findall(str(text).lower())


def _hash_token(token: str, n_buckets: int) -> int:
    h = 2166136261
    for ch in token:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h % n_buckets


def build_item_vectors(items_df: pd.DataFrame, item_col: str, text_col: str,
                        n_buckets: int = 256) -> tuple:
    item_ids = items_df[item_col].tolist()
    vectors = np.zeros((len(item_ids), n_buckets), dtype=np.float32)
    for row_idx, text in enumerate(items_df[text_col]):
        for tok in _tokenize(text):
            vectors[row_idx, _hash_token(tok, n_buckets)] += 1.0
    # In FAISS, cosine similarity is equivalent to inner product
    # (IndexFlatIP) on L2-normalized vectors -- hence the normalization.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms
    return item_ids, vectors


def main():
    if faiss is None:
        raise ImportError("faiss is not installed. Install it with 'pip install faiss-cpu'.")

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--index-path", default="data/item_index.faiss",
                         help="File path where the FAISS index will be saved/read")
    parser.add_argument("--n-buckets", type=int, default=256)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    items_path = os.path.join(args.data_path, args.items_file)
    items_df = load_item_data(items_path)
    item_col = "item_id"
    text_col = "item_id_aciklama"

    # ------------------------------------------------------------------
    # STEP 1: VECTORIZATION + BUILDING THE INDEX (expensive but one-time)
    # ------------------------------------------------------------------
    print("[1/3] Computing item vectors (normally the most expensive step)...")
    t0 = time.time()
    item_ids, vectors = build_item_vectors(items_df, item_col, text_col, args.n_buckets)
    print(f"      -> {time.time() - t0:.2f}s, {len(item_ids)} items, {vectors.shape[1]} dimensions")

    index = faiss.IndexFlatIP(args.n_buckets)  # IP = Inner Product (= cosine on normalized vectors)
    index.add(vectors)
    faiss.write_index(index, args.index_path)
    print(f"      -> FAISS index saved to disk: {args.index_path}")

    # ------------------------------------------------------------------
    # STEP 2: LOAD THE INDEX FROM DISK (this is where we START on the
    # next run, skipping step 1 entirely -- this is where the real
    # savings come from)
    # ------------------------------------------------------------------
    print("\n[2/3] Reloading the index from disk (as if this were a fresh run)...")
    t0 = time.time()
    loaded_index = faiss.read_index(args.index_path)
    print(f"      -> {time.time() - t0:.4f}s -- the entire vectorization step was SKIPPED")

    # ------------------------------------------------------------------
    # STEP 3: QUERYING (find items closest to a user profile)
    # ------------------------------------------------------------------
    print("\n[3/3] Example query: using the first item's vector as a stand-in "
          f"for a 'user profile' and searching for the closest {args.k} items...")
    query_vector = vectors[0:1]  # in real usage: the user's profile vector
    t0 = time.time()
    distances, neighbor_positions = loaded_index.search(query_vector, args.k)
    query_time = time.time() - t0
    print(f"      -> search time: {query_time*1000:.3f} ms")

    print("\n      Closest items (item_id, similarity_score):")
    for pos, dist in zip(neighbor_positions[0], distances[0]):
        print(f"        {item_ids[pos]}  ({dist:.4f})")

    print("\nSUMMARY: Vectorization was done once and written to disk. On every "
          "subsequent run (e.g. while repeatedly testing main.py), only the "
          "'load index + query' steps run -- these take milliseconds, and the "
          "vectorization step (which can take minutes/hours) is skipped entirely.")


if __name__ == "__main__":
    main()
