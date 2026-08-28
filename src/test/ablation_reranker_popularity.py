"""
ablation_reranker_popularity.py
---------------------------------
Ablation to confirm the finding from diagnose_reranker_candidates.py:
trains the Two-Stage Reranker with and without the item_popularity
feature (via the exclude_features parameter) and compares Cold/Warm
Hit Rate@10 between the two.

Usage:
    python -m src.test.ablation_reranker_popularity --data-path ./data \
        --item-cold-threshold 5 --fit-user-sample-frac 0.3
"""
from __future__ import annotations
import argparse
import os

from main import MODEL_REGISTRY
from src.util.data_loading import load_user_event_data, load_item_data
from src.util.evaluation import global_temporal_split
from src.test.diagnose_reranker_candidates import run_with_heartbeat
from src.util.evaluation import evaluate_item_coldstart


def parse_args():
    parser = argparse.ArgumentParser(
        description="Two-Stage Reranker: what happens to cold-start when item_popularity is removed (ablation)"
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default="user_event_data_clean.csv")
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--item-cold-threshold", type=int, default=5)
    parser.add_argument("--click-weight", type=float, default=1.0)
    parser.add_argument("--purchase-weight", type=float, default=3.0)
    # reranker parameters -- SAME defaults as test_reranker_coldstart.py
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--n-candidates", type=int, default=50)
    parser.add_argument("--inner-test-ratio", type=float, default=0.2)
    parser.add_argument("--num-boost-round", type=int, default=100)
    parser.add_argument("--fit-user-sample-frac", type=float, default=1.0,
                         help="Fraction of training users to sample for fit(), for speed. Keeping "
                              "this SAME as the ratio used in the full-model diagnose script "
                              "matters for a fair comparison.")
    parser.add_argument("--k", type=int, default=10)
    return parser.parse_args()


def _fit_variant(model_cls, weights, args, train_df_for_fit, items_df, exclude_features, label):
    print(f"\n{'='*70}\n[{label}] training (exclude_features={exclude_features})\n{'='*70}")
    model = model_cls(
        weights=weights, n_neighbors=args.n_neighbors, n_candidates=args.n_candidates,
        inner_test_ratio=args.inner_test_ratio, num_boost_round=args.num_boost_round,
        exclude_features=exclude_features,
    )
    run_with_heartbeat(lambda: model.fit(train_df_for_fit, items_df=items_df), label=f"{label} fit()")
    print(f"  [{label}] feature importance ranking: "
          f"{sorted(model.feature_importance_.items(), key=lambda x: -x[1])}")
    return model


def main():
    args = parse_args()
    weights = {"click": args.click_weight, "purchase": args.purchase_weight}

    print("[1/4] Loading data...")
    events_df = load_user_event_data(os.path.join(args.data_path, args.events_file))
    items_df = load_item_data(os.path.join(args.data_path, args.items_file))

    print("[2/4] Splitting...")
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

    model_cls = MODEL_REGISTRY["two_stage_reranker"]

    print("[3/4] Training two models (full vs. item_popularity removed)...")
    model_full = _fit_variant(model_cls, weights, args, train_df_for_fit, items_df,
                               exclude_features=None, label="FULL MODEL")
    model_no_pop = _fit_variant(model_cls, weights, args, train_df_for_fit, items_df,
                                 exclude_features=["item_popularity"], label="ABLATION (pop removed)")

    test_user_ids = test_df["client_id"].unique().tolist()
    print("\n[4/4] warm_cache + item cold-start evaluation...")

    results = {}
    for label, model in [("FULL MODEL", model_full), ("ABLATION (pop removed)", model_no_pop)]:
        run_with_heartbeat(lambda: model.warm_cache(test_user_ids), label=f"{label} warm_cache()")
        result = evaluate_item_coldstart(
            recommend_fn=lambda uid: model.recommend(uid, k=args.k),
            train_df=train_df, test_df=test_df, k=args.k,
            item_cold_threshold=args.item_cold_threshold,
        )
        results[label] = result

    print("\n" + "#" * 78)
    print(f"# ABLATION SUMMARY -- Hit Rate@{args.k} (item cold-start)")
    print("#" * 78)
    print(f"{'Model':<28}{'ColdHitRate':>14}{'WarmHitRate':>14}{'n_cold':>10}{'n_warm':>10}")
    print(f"{'Item-KNN (reference)':<28}{'0.0002':>14}{'0.0636':>14}{'':>10}{'':>10}")
    print(f"{'Hybrid weighted (reference)':<28}{'0.0061':>14}{'0.0501':>14}{'':>10}{'':>10}")
    for label, res in results.items():
        print(f"{label:<28}{res['cold_hit_rate@k']:>14.4f}{res['warm_hit_rate@k']:>14.4f}"
              f"{res['n_cold_rows']:>10}{res['n_warm_rows']:>10}")

    cold_full = results["FULL MODEL"]["cold_hit_rate@k"]
    cold_ablation = results["ABLATION (pop removed)"]["cold_hit_rate@k"]
    warm_full = results["FULL MODEL"]["warm_hit_rate@k"]
    warm_ablation = results["ABLATION (pop removed)"]["warm_hit_rate@k"]

    print("\nINTERPRETATION:")
    if cold_ablation > cold_full:
        print(f"  Removing item_popularity RAISED Cold Hit Rate from {cold_full:.4f} -> {cold_ablation:.4f} "
              f"-- hypothesis CONFIRMED: the popularity feature was suppressing cold items.")
    else:
        print(f"  Removing item_popularity changed Cold Hit Rate from {cold_full:.4f} -> {cold_ablation:.4f} "
              f"-- did not move in the expected direction, hypothesis NOT confirmed as stated, another "
              f"cause should be sought (e.g. weakness in content_score on the candidate generation side "
              f"-- recall from the diagnose script that the cold candidate-pool entry rate is already "
              f"low (0.93%)).")
    warm_delta_pct = 100 * (warm_ablation - warm_full) / warm_full if warm_full > 0 else float("nan")
    print(f"  Warm Hit Rate change: {warm_full:.4f} -> {warm_ablation:.4f} ({warm_delta_pct:+.1f}%%) "
          f"-- this cost should be weighed together with the gain on the cold side "
          f"(a trade-off consistent with the main finding's message that 'not every aggregate improvement comes for free').")


if __name__ == "__main__":
    main()
