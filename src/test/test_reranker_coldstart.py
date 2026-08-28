"""
test_reranker_coldstart.py
----------------------------
Item cold-start test for the Two-Stage Reranker, checking whether its
strong aggregate result masks a popularity-overfit blind spot similar
to plain Item-KNN's.

Usage:
    python test_reranker_coldstart.py --data-path ./data
"""

from __future__ import annotations
import argparse
import os

from main import MODEL_REGISTRY
from src.util.data_loading import load_user_event_data, load_item_data
from src.util.evaluation import global_temporal_split, evaluate_item_coldstart


def parse_args():
    parser = argparse.ArgumentParser(description="Item cold-start test for Two-Stage Reranker")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default="user_event_data_clean.csv")
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--item-cold-threshold", type=int, default=5,
                         help="Default is 5, to stay CONSISTENT with the other cold-start tests in the project.")
    parser.add_argument("--click-weight", type=float, default=1.0)
    parser.add_argument("--purchase-weight", type=float, default=3.0)
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--n-candidates", type=int, default=50)
    parser.add_argument("--inner-test-ratio", type=float, default=0.2)
    parser.add_argument("--num-boost-round", type=int, default=100)
    parser.add_argument("--fit-user-sample-frac", type=float, default=1.0,
                         help="Fraction (0-1) of training users to sample for fit(). Since it's "
                              "slow on the full data, you can speed it up by passing e.g. 0.2 "
                              "(i.e. 20%%) -- given that the result at the 39K-user threshold "
                              "already turned out strong, a similar-sized sample on the full "
                              "data should be statistically sufficient too.")
    return parser.parse_args()


def main():
    args = parse_args()
    weights = {"click": args.click_weight, "purchase": args.purchase_weight}

    print("[1/4] Loading data...")
    events_df = load_user_event_data(os.path.join(args.data_path, args.events_file))
    items_df = load_item_data(os.path.join(args.data_path, args.items_file))
    print(f"      Total interactions: {len(events_df):,}")

    print("[2/4] Doing the outer split (train/test)...")
    train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    print(f"      train: {len(train_df):,} | test: {len(test_df):,}")

    if args.fit_user_sample_frac < 1.0:
        print(f"      NOTE: %{args.fit_user_sample_frac*100:.0f} of training users will be "
              f"sampled for fit() (for speed). train_df itself is unchanged, only the user "
              f"set the reranker uses to produce its inner training candidates is shrunk.")
        sampled_users = train_df["client_id"].drop_duplicates().sample(
            frac=args.fit_user_sample_frac, random_state=42
        )
        train_df_for_fit = train_df[train_df["client_id"].isin(sampled_users)]
        print(f"      rows to be used for fit(): {len(train_df_for_fit):,} "
              f"(%{100*len(train_df_for_fit)/len(train_df):.1f} of full train)")
    else:
        train_df_for_fit = train_df

    print("[3/4] Training Two-Stage Reranker (this stage may take a while)...")
    model_cls = MODEL_REGISTRY["two_stage_reranker"]
    model = model_cls(
        weights=weights, n_neighbors=args.n_neighbors, n_candidates=args.n_candidates,
        inner_test_ratio=args.inner_test_ratio, num_boost_round=args.num_boost_round,
    )
    model.fit(train_df_for_fit, items_df=items_df)

    test_user_ids = test_df["client_id"].unique().tolist()
    if hasattr(model, "warm_cache"):
        model.warm_cache(test_user_ids)

    print(f"[4/4] Item cold-start evaluation (threshold={args.item_cold_threshold})...")
    result = evaluate_item_coldstart(
        recommend_fn=lambda user_id: model.recommend(user_id, k=args.k),
        train_df=train_df,
        test_df=test_df,
        k=args.k,
        item_cold_threshold=args.item_cold_threshold,
    )

    print("\n" + "=" * 70)
    print("COMPARISON (against the Item-KNN / Hybrid numbers on slide 5)")
    print("=" * 70)
    print(f"{'Model':<25}{'Cold Hit Rate@10':>20}{'Warm Hit Rate@10':>20}")
    print(f"{'Item-KNN (reference)':<25}{'0.0002':>20}{'0.0636':>20}")
    print(f"{'Hybrid (weighted)':<25}{'0.0061':>20}{'0.0501':>20}")
    print(f"{'Two-Stage Reranker':<25}{result['cold_hit_rate@k']:>20.4f}{result['warm_hit_rate@k']:>20.4f}")
    print("\nINTERPRETATION:")
    print("  If reranker cold hit rate is close to/above Hybrid's (0.0061) -> it hasn't overfit to popularity, it's also helping on cold-start")
    print("  If reranker cold hit rate is close to Item-KNN's (0.0002)     -> it has overfit to popularity, the aggregate success may be masking the cold item")


if __name__ == "__main__":
    main()
