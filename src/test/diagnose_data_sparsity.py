"""
diagnose_data_sparsity.py
---------------------------
Quantifies whether the weak item cold-start performance seen across
models stems from the data itself (only 5 days of interactions) rather
than a code bug, along two dimensions:
  A) SPARSITY: time span, catalog size vs. interaction volume, cold item ratio.
  B) DIVERSITY: how similar/boilerplate listing texts are (BM25 nearest-
     neighbor similarity, exact-duplicate rate).

Usage:
    python -m src.test.diagnose_data_sparsity --data-path ./data
"""
from __future__ import annotations
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.util.data_loading import load_user_event_data, load_item_data
from src.models.bm25_content import compute_bm25_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Data sparsity and listing text diversity diagnostic")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default="user_event_data_clean.csv")
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--item-cold-threshold", type=int, default=5)
    parser.add_argument("--nn-sample-size", type=int, default=20_000,
                         help="Item sample size for which nearest-neighbor similarity is computed "
                              "(brute-force cosine NN over the full catalog can be expensive).")
    return parser.parse_args()


def main():
    args = parse_args()

    print("[1/4] Loading data...")
    events_df = load_user_event_data(os.path.join(args.data_path, args.events_file))
    items_df = load_item_data(os.path.join(args.data_path, args.items_file))

    # ------------------------------------------------------------------
    # A) SPARSITY
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("A) SPARSITY")
    print("=" * 70)

    if "timestamp" in events_df.columns:
        span = events_df["timestamp"].max() - events_df["timestamp"].min()
        print(f"  time span             : {events_df['timestamp'].min()} -> {events_df['timestamp'].max()} "
              f"({span})")

    n_events = len(events_df)
    n_users = events_df["client_id"].nunique()
    n_items_catalog = len(items_df)
    n_items_with_interaction = events_df["item_id"].nunique()
    print(f"  total interactions    : {n_events:,}")
    print(f"  distinct users        : {n_users:,}")
    print(f"  items in catalog      : {n_items_catalog:,}")
    print(f"  items with at least 1 interaction : {n_items_with_interaction:,} "
          f"(%{100*n_items_with_interaction/n_items_catalog:.1f} of the catalog)")
    print(f"  items with NO interaction at all  : {n_items_catalog - n_items_with_interaction:,} "
          f"(%{100*(1 - n_items_with_interaction/n_items_catalog):.1f} of the catalog)")

    item_counts = events_df.groupby("item_id").size()
    user_counts = events_df.groupby("client_id").size()
    print(f"\n  interactions per item  -- mean: {item_counts.mean():.2f} | median: {item_counts.median():.0f} "
          f"| p90: {item_counts.quantile(0.9):.0f} | max: {item_counts.max():,}")
    print(f"  interactions per user -- mean: {user_counts.mean():.2f} | median: {user_counts.median():.0f} "
          f"| p90: {user_counts.quantile(0.9):.0f} | max: {user_counts.max():,}")

    n_cold = int((item_counts < args.item_cold_threshold).sum())
    n_cold_plus_unseen = (n_items_catalog - n_items_with_interaction) + n_cold
    print(f"\n  cold items (< {args.item_cold_threshold} interactions, INCLUDING never-seen items): "
          f"{n_cold_plus_unseen:,} / {n_items_catalog:,} = %{100*n_cold_plus_unseen/n_items_catalog:.1f}")
    print(f"  (only those with at least 1 interaction but remaining under < {args.item_cold_threshold}: {n_cold:,})")

    # Sanity check: user-to-catalog ratio -- classic collaborative
    # filtering needs enough repetition (co-occurrence) per catalog item to work.
    print(f"\n  interactions / catalog ratio (how many times an average item was seen) : "
          f"{n_events / n_items_catalog:.2f}")
    print(f"  interactions / user ratio (how many users, how many interactions)      : "
          f"{n_events / n_users:.2f}")

    # ------------------------------------------------------------------
    # B) DIVERSITY (listing text)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("B) LISTING TEXT DIVERSITY")
    print("=" * 70)

    text_col = "item_id_aciklama" if "item_id_aciklama" in items_df.columns else items_df.columns[-1]
    texts_full = items_df[text_col].fillna("").astype(str)
    text_lengths = texts_full.str.split().apply(len)
    print(f"  text column           : '{text_col}'")
    print(f"  word count -- mean: {text_lengths.mean():.1f} | median: {text_lengths.median():.0f}")

    n_empty = int((text_lengths == 0).sum())
    print(f"  empty description     : {n_empty:,} (%{100*n_empty/len(items_df):.2f})")

    n_exact_dup = int(items_df.duplicated(subset=[text_col]).sum())
    print(f"  items with an EXACTLY IDENTICAL description : {n_exact_dup:,} / {len(items_df):,} "
          f"(%{100*n_exact_dup/len(items_df):.1f}) -- if this ratio is high, BM25 can never "
          f"tell these items apart; whichever one surfaces, the others get the same score.")

    print(f"\n  building BM25 vectors and computing nearest-neighbor similarity "
          f"(sample: {min(args.nn_sample_size, len(items_df)):,} items)...")
    if len(items_df) > args.nn_sample_size:
        sample_idx = items_df.sample(n=args.nn_sample_size, random_state=42).index
        items_sample = items_df.loc[sample_idx].reset_index(drop=True)
    else:
        items_sample = items_df.reset_index(drop=True)

    texts_sample = items_sample[text_col].fillna("").astype(str).tolist()
    bm25_matrix = compute_bm25_matrix(texts_sample)

    nn = NearestNeighbors(n_neighbors=2, metric="cosine")  # k=2: itself + nearest neighbor
    nn.fit(bm25_matrix)
    distances, _ = nn.kneighbors(bm25_matrix)
    nearest_neighbor_sim = 1 - distances[:, 1]  # column 0 is itself (distance=0), column 1 is the nearest neighbor

    print(f"  nearest-neighbor BM25-cosine similarity (1.0 = indistinguishable, 0.0 = unrelated):")
    print(f"    mean: {nearest_neighbor_sim.mean():.3f} | median: {np.median(nearest_neighbor_sim):.3f}")
    print(f"    %{100*(nearest_neighbor_sim > 0.95).mean():.1f} are >0.95 similar to some other item "
          f"(near-duplicate)")
    print(f"    %{100*(nearest_neighbor_sim > 0.80).mean():.1f} are >0.80 similar to some other item")

    print("\n" + "=" * 70)
    print("INTERPRETATION GUIDE")
    print("=" * 70)
    print("  - If the 'interactions/catalog ratio' is low (e.g. single-digit) -> the catalog is")
    print("    TOO LARGE relative to a 5-day data volume; co-occurrence (Item-KNN's fuel) is")
    print("    inherently sparse -- this is a limit of the data, not the model.")
    print("  - If the 'cold item ratio' (< threshold + never-seen) is high -> the item")
    print("    cold-start test set itself is already massive, so a low Cold Hit Rate is an")
    print("    EXPECTED outcome, more a consequence of the test set's nature than model failure.")
    print("  - If the nearest-neighbor BM25 similarity is high (e.g. median >0.7-0.8) or the")
    print("    exact-duplicate ratio is high -> listing texts are close to BOILERPLATE (on")
    print("    kariyer.net, company/template text may be repeated), BM25's potential to extract")
    print("    a discriminative signal from content is structurally low -- no amount of tuning")
    print("    can push past this ceiling.")


if __name__ == "__main__":
    main()
