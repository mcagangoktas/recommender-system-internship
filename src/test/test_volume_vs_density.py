"""
test_volume_vs_density.py
----------------------------
Separates whether Two-Tower's drop under a min_interactions=20 density
filter is caused by the increase in density itself, or simply by the
resulting loss in raw data volume (~8.5M -> ~3.5M rows). Builds a
RANDOM subset with the same row count as the 20-threshold filtered set
(no density filter applied) and evaluates on it for comparison.

Usage:
    python test_volume_vs_density.py --data-path ./data --target-rows 3500000
    # or: python test_volume_vs_density.py --data-path ./data --match-threshold 20
"""

from __future__ import annotations
import argparse
import json
import os
import time

import pandas as pd

from main import MODEL_REGISTRY
from src.util.data_loading import load_user_event_data, load_item_data
from src.util.evaluation import global_temporal_split, evaluate_model


def filter_dense_subset(events_df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    """Same logic as the 20-threshold filter -- used to find the target row count."""
    if min_interactions <= 1:
        return events_df.copy()
    df = events_df.copy()
    prev_len = -1
    while len(df) != prev_len:
        prev_len = len(df)
        client_counts = df.groupby("client_id").size()
        item_counts = df.groupby("item_id").size()
        valid_clients = client_counts[client_counts >= min_interactions].index
        valid_items = item_counts[item_counts >= min_interactions].index
        df = df[df["client_id"].isin(valid_clients) & df["item_id"].isin(valid_items)]
    return df


def build_two_tower(weights: dict, args: argparse.Namespace):
    model_cls = MODEL_REGISTRY["two_tower"]
    return model_cls(
        weights=weights, id_dim=args.id_dim, hidden_dim=args.hidden_dim,
        output_dim=args.output_dim, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.lr,
    )


def run_and_evaluate(events_df: pd.DataFrame, weights: dict, args: argparse.Namespace, items_df=None) -> dict:
    train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError("Train or test ended up empty after the split.")

    model = build_two_tower(weights, args)

    fit_start = time.time()
    model.fit(train_df, items_df=items_df)
    fit_seconds = time.time() - fit_start

    test_user_ids = test_df["client_id"].unique().tolist()
    model.warm_cache(test_user_ids)

    scores = evaluate_model(
        recommend_fn=lambda user_id: model.recommend(user_id, k=args.k),
        test_df=test_df,
        k=args.k,
    )
    scores["fit_time_sec"] = round(fit_seconds, 2)
    scores["train_rows"] = len(train_df)
    scores["test_rows"] = len(test_df)
    return scores


def parse_args():
    parser = argparse.ArgumentParser(description="Test to separate density vs. volume effects (Two-Tower)")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default="user_event_data_clean.csv")
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--target-rows", type=int, default=None,
                         help="Target row count for the random subset. If not given, --match-threshold is used.")
    parser.add_argument("--match-threshold", type=int, default=20,
                         help="Matches the row count of the set filtered with this threshold (if target-rows is not given).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--click-weight", type=float, default=1.0)
    parser.add_argument("--purchase-weight", type=float, default=3.0)
    parser.add_argument("--id-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--output", type=str, default="volume_vs_density_results.json")
    return parser.parse_args()


def main():
    args = parse_args()
    weights = {"click": args.click_weight, "purchase": args.purchase_weight}

    print("[1/4] Loading full data...")
    events_path = os.path.join(args.data_path, args.events_file)
    events_df = load_user_event_data(events_path)
    print(f"      Total interactions: {len(events_df):,}")

    items_df = None
    items_path = os.path.join(args.data_path, args.items_file)
    if os.path.isfile(items_path):
        items_df = load_item_data(items_path)

    target_rows = args.target_rows
    if target_rows is None:
        print(f"[2/4] Finding target row count (set filtered with threshold={args.match_threshold})...")
        dense_subset = filter_dense_subset(events_df, args.match_threshold)
        target_rows = len(dense_subset)
        print(f"      Threshold={args.match_threshold} filtered set: {target_rows:,} rows")
    else:
        print(f"[2/4] Target row count given manually: {target_rows:,}")

    if target_rows >= len(events_df):
        raise ValueError("Target row count is greater than/equal to the full data -- wrong threshold/target-rows.")

    print(f"[3/4] Drawing a RANDOM sample of {target_rows:,} rows from the full data (seed={args.seed})...")
    random_subset = events_df.sample(n=target_rows, random_state=args.seed).sort_values('timestamp')
    
    print(f"      Random subset: {len(random_subset):,} rows, "
          f"{random_subset['client_id'].nunique():,} clients, "
          f"{random_subset['item_id'].nunique():,} items")

    print(f"[4/4] Training and evaluating Two-Tower on the random subset...")
    metrics = run_and_evaluate(random_subset, weights, args, items_df=items_df)
    print(f"      -> {metrics}")

    result = {
        "target_rows": target_rows,
        "match_threshold": args.match_threshold if args.target_rows is None else None,
        "seed": args.seed,
        **metrics,
    }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResult saved: {args.output}")

    print("\n" + "=" * 70)
    print("COMPARISON (fill in manually / this script only produces the random-subset row)")
    print("=" * 70)
    print(f"{'Run':<30}{'Row Count':>15}{'NDCG@10':>15}")
    print(f"{'Full data (reference)':<30}{'~8.5M':>15}{'0.0093':>15}")
    print(f"{'20-threshold (dense, less data)':<30}{target_rows:>15,}{'0.0053':>15}")
    ndcg_col = [c for c in metrics if "ndcg" in c.lower()]
    ndcg_val = metrics[ndcg_col[0]] if ndcg_col else "?"
    print(f"{'Random subset (this run)':<30}{len(random_subset):>15,}{str(ndcg_val):>15}")
    print("\nINTERPRETATION:")
    print("  If the random subset result is close to 0.0093        -> the problem is the DENSITY FILTER itself")
    print("  If the random subset result is close to/below 0.0053  -> the problem is PURE DATA VOLUME (the threshold filter is innocent)")


if __name__ == "__main__":
    main()
