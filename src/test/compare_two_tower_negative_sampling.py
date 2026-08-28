"""
compare_two_tower_negative_sampling.py
----------------------------------------
Trains Two-Tower with two negative sampling strategies -- "popularity"
(default, one sampled negative per positive) and "in_batch" (other
users' positives in the batch as free negatives, logQ-corrected) --
and compares overall metrics plus item cold-start Hit Rate.

(Session/impression-based negative sampling isn't included: the data's
search_id groups only interacted-with rows, with no true impression info.)

Usage:
    python -m src.test.compare_two_tower_negative_sampling --data-path ./data \
        --epochs 15 --item-cold-threshold 5
"""
from __future__ import annotations
import argparse
import os
import threading
import time

from src.models.two_tower import TwoTowerRecommender
from src.util.data_loading import load_user_event_data, load_item_data
from src.util.evaluation import global_temporal_split, evaluate_model, evaluate_item_coldstart


def _heartbeat(stop_event: threading.Event, label: str, interval_sec: int = 30):
    start = time.time()
    while not stop_event.is_set():
        stop_event.wait(interval_sec)
        if not stop_event.is_set():
            print(f"      ... [{label}] still running, elapsed: {(time.time()-start)/60:.1f} min", flush=True)


def run_with_heartbeat(fn, label: str, interval_sec: int = 30):
    stop_event = threading.Event()
    t = threading.Thread(target=_heartbeat, args=(stop_event, label, interval_sec), daemon=True)
    t.start()
    start = time.time()
    try:
        result = fn()
    finally:
        stop_event.set()
        t.join(timeout=1)
    print(f"      [{label}] finished, total time: {(time.time()-start)/60:.1f} min", flush=True)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Two-Tower: popularity vs in-batch negative sampling comparison")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default="user_event_data_clean.csv")
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--item-cold-threshold", type=int, default=5)
    parser.add_argument("--click-weight", type=float, default=1.0)
    parser.add_argument("--purchase-weight", type=float, default=3.0)
    # two_tower parameters -- consistent with main.py's defaults
    parser.add_argument("--id-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--popularity-alpha", type=float, default=0.75,
                         help="Only used for 'popularity' mode.")
    parser.add_argument("--in-batch-temperature", type=float, default=0.05,
                         help="Only used for 'in_batch' mode.")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--fit-user-sample-frac", type=float, default=1.0,
                         help="User sampling ratio for training (for speed).")
    return parser.parse_args()


def _fit_and_eval(label, negative_sampling, args, weights, train_df_for_fit, train_df, test_df, items_df):
    print(f"\n{'='*70}\n[{label}] negative_sampling={negative_sampling!r}\n{'='*70}")
    model = TwoTowerRecommender(
        id_dim=args.id_dim, hidden_dim=args.hidden_dim, output_dim=args.output_dim,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr,
        weights=weights, popularity_alpha=args.popularity_alpha,
        negative_sampling=negative_sampling, in_batch_temperature=args.in_batch_temperature,
    )
    run_with_heartbeat(lambda: model.fit(train_df_for_fit, items_df=items_df), label=f"{label} fit()")

    test_user_ids = test_df["client_id"].unique().tolist()
    run_with_heartbeat(lambda: model.warm_cache(test_user_ids), label=f"{label} warm_cache()")

    overall = evaluate_model(
        recommend_fn=lambda uid: model.recommend(uid, k=args.k),
        test_df=test_df, k=args.k,
    )
    print(f"  [{label}] overall metrics @{args.k}: "
          + ", ".join(f"{k}={v:.4f}" for k, v in overall.items()))

    coldstart = evaluate_item_coldstart(
        recommend_fn=lambda uid: model.recommend(uid, k=args.k),
        train_df=train_df, test_df=test_df, k=args.k,
        item_cold_threshold=args.item_cold_threshold,
    )
    return {"overall": overall, "coldstart": coldstart}


def main():
    args = parse_args()
    weights = {"click": args.click_weight, "purchase": args.purchase_weight}

    print("[1/3] Loading data...")
    events_df = load_user_event_data(os.path.join(args.data_path, args.events_file))
    items_df = load_item_data(os.path.join(args.data_path, args.items_file))

    print("[2/3] Splitting...")
    train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    print(f"      train: {len(train_df):,} | test: {len(test_df):,}")

    if args.fit_user_sample_frac < 1.0:
        sampled_users = train_df["client_id"].drop_duplicates().sample(
            frac=args.fit_user_sample_frac, random_state=42
        )
        train_df_for_fit = train_df[train_df["client_id"].isin(sampled_users)]
        print(f"      %{args.fit_user_sample_frac*100:.0f} user sample for fit(): "
              f"{len(train_df_for_fit):,} rows")
    else:
        train_df_for_fit = train_df

    print("[3/3] Training and evaluating two models...")
    result_pop = _fit_and_eval("POPULARITY (current/baseline)", "popularity",
                                args, weights, train_df_for_fit, train_df, test_df, items_df)
    result_inbatch = _fit_and_eval("IN_BATCH (new)", "in_batch",
                                    args, weights, train_df_for_fit, train_df, test_df, items_df)

    print("\n" + "#" * 78)
    print(f"# SUMMARY -- Two-Tower negative sampling comparison (k={args.k})")
    print("#" * 78)
    print(f"\n{'Model':<32}{'Precision':>12}{'Recall':>12}{'NDCG':>12}")
    for label, res in [("popularity (baseline)", result_pop), ("in_batch (new)", result_inbatch)]:
        ov = res["overall"]
        # The key names in the METRICS dict may vary depending on
        # evaluation.py, so we print whatever is present as-is.
        print(f"{label:<32}" + "".join(f"{v:>12.4f}" for v in ov.values()))
    print(f"  (column order: {list(result_pop['overall'].keys())})")

    print(f"\n{'Model':<32}{'ColdHitRate':>14}{'WarmHitRate':>14}")
    for label, res in [("popularity (baseline)", result_pop), ("in_batch (new)", result_inbatch)]:
        cs = res["coldstart"]
        print(f"{label:<32}{cs['cold_hit_rate@k']:>14.4f}{cs['warm_hit_rate@k']:>14.4f}")

    cold_pop = result_pop["coldstart"]["cold_hit_rate@k"]
    cold_inbatch = result_inbatch["coldstart"]["cold_hit_rate@k"]
    print("\nINTERPRETATION:")
    if cold_inbatch > cold_pop:
        print(f"  Cold Hit Rate ROSE from {cold_pop:.4f} -> {cold_inbatch:.4f} with in_batch.")
    else:
        print(f"  Cold Hit Rate went from {cold_pop:.4f} -> {cold_inbatch:.4f} with in_batch -- did not rise.")
    print("  Don't ignore the change in overall metrics either -- if a gain on the cold")
    print("  side comes at a cost on the warm/overall side (as in the reranker ablation)")
    print("  this is a trade-off, not an automatic 'improvement'.")


if __name__ == "__main__":
    main()
