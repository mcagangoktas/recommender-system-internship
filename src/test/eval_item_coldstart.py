import argparse
import os

from src.util.data_loading import load_user_event_data, load_item_data
from src.util.evaluation import global_temporal_split, evaluate_item_coldstart
from src.models.item_based_knn import ItemBasedKNNRecommender
from src.models.hybrid_cold_start import HybridColdStartRecommender


def run_one(model, train_df, test_df, args):
    return evaluate_item_coldstart(
        recommend_fn=lambda uid: model.recommend(uid, k=args.k),
        train_df=train_df,
        test_df=test_df,
        k=args.k,
        item_cold_threshold=args.item_cold_threshold,
    )


def main():
    parser = argparse.ArgumentParser(description="Item cold-start comparison (item_knn vs hybrid_cold_start)")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default="user_event_data_clean.csv")
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--click-weight", type=float, default=1.0)
    parser.add_argument("--purchase-weight", type=float, default=3.0)
    parser.add_argument("--n-neighbors", type=int, default=120)
    parser.add_argument("--item-cold-threshold", type=int, default=5,
                         help="items with FEWER than this many interactions in train are considered 'cold'")
    parser.add_argument("--alpha", type=float, default=0.5,
                         help="collab weight for hybrid_cold_start (strategy=weighted)")
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    items_path = os.path.join(args.data_path, args.items_file)
    print(f"Loading data: {events_path}, {items_path}")
    events_df = load_user_event_data(events_path)
    items_df = load_item_data(items_path)

    train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    weights = {"click": args.click_weight, "purchase": args.purchase_weight}
    test_user_ids = test_df["client_id"].unique().tolist()

    print("\n" + "=" * 70)
    print("[1/3] item_knn (baseline)")
    print("=" * 70)
    item_knn = ItemBasedKNNRecommender(weights=weights, n_neighbors=args.n_neighbors)
    item_knn.fit(train_df)
    item_knn.warm_cache(test_user_ids)
    result_item_knn = run_one(item_knn, train_df, test_df, args)

    print("\n" + "=" * 70)
    print(f"[2/3] hybrid_cold_start (strategy=weighted, alpha={args.alpha})")
    print("=" * 70)
    hybrid_weighted = HybridColdStartRecommender(
        weights=weights, n_neighbors=args.n_neighbors, strategy="weighted", alpha=args.alpha
    )
    hybrid_weighted.fit(train_df, items_df=items_df)
    hybrid_weighted.warm_cache(test_user_ids)
    result_hybrid_weighted = run_one(hybrid_weighted, train_df, test_df, args)

    print("\n" + "=" * 70)
    print(f"[3/3] hybrid_cold_start (strategy=rrf, rrf_k={args.rrf_k})")
    print("=" * 70)
    hybrid_rrf = HybridColdStartRecommender(
        weights=weights, n_neighbors=args.n_neighbors, strategy="rrf", rrf_k=args.rrf_k
    )
    hybrid_rrf.fit(train_df, items_df=items_df)
    hybrid_rrf.warm_cache(test_user_ids)
    result_hybrid_rrf = run_one(hybrid_rrf, train_df, test_df, args)

    all_results = {
        "item_knn (baseline)": result_item_knn,
        f"hybrid weighted (alpha={args.alpha})": result_hybrid_weighted,
        f"hybrid rrf (rrf_k={args.rrf_k})": result_hybrid_rrf,
    }

    print("\n\n" + "#" * 80)
    print(f"# SUMMARY TABLE -- Hit Rate@{args.k} (was the ACTUAL item in the test row caught in the top-k?)")
    print("#" * 80)
    header = f"{'Model':<32} {'ColdItem_HitRate':<18} {'WarmItem_HitRate':<18} {'n_cold_rows':<14} {'n_warm_rows'}"
    print(header)
    for name, res in all_results.items():
        print(
            f"{name:<32} "
            f"{res['cold_hit_rate@k']:<18.4f} "
            f"{res['warm_hit_rate@k']:<18.4f} "
            f"{res['n_cold_rows']:<14} "
            f"{res['n_warm_rows']}"
        )


if __name__ == "__main__":
    main()
