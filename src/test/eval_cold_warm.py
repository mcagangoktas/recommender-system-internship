import argparse
import os
from src.util.data_loading import load_item_data, load_user_event_data
from src.util.evaluation import global_temporal_split, evaluate_cold_vs_warm_users
from src.models.item_based_knn import ItemBasedKNNRecommender
from src.models.hybrid_cold_start import HybridColdStartRecommender


def run_one(model, train_df, test_df, args):
    return evaluate_cold_vs_warm_users(
        recommend_fn=lambda uid: model.recommend(uid, k=args.k),
        train_df=train_df,
        test_df=test_df,
        k=args.k,
        cold_threshold=args.cold_user_threshold,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default='user_event_data_clean.csv')
    parser.add_argument("--items-file", default='item_information_clean.csv')
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument('--click-weight', type=float, default=1.0)
    parser.add_argument('--purchase-weight', type=float, default=3.0)
    parser.add_argument('--n-neighbors', type=int, default=80, help='Number of neighbors for Item/User-Based KNN.')
    parser.add_argument('--cold-user-threshold', type=int, default=5)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--rrf-k', type=int, default=60)
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    items_path = os.path.join(args.data_path, args.items_file)
    print(f'Loading data: {events_path}, {items_path}')
    events_df = load_user_event_data(events_path)
    items_df = load_item_data(items_path)

    train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    weights = {"click": args.click_weight, "purchase": args.purchase_weight}

    print("[1/3] item_knn (baseline)")
    item_knn = ItemBasedKNNRecommender(weights=weights, n_neighbors=args.n_neighbors)
    item_knn.fit(train_df)
    test_user_ids = test_df['client_id'].unique().tolist()
    item_knn.warm_cache(test_user_ids)
    result_item_knn = run_one(item_knn, train_df, test_df, args)

    print(f"\n[2/3] hybrid_cold_start (strategy=weighted), alpha={args.alpha})")
    hybrid_weighted = HybridColdStartRecommender(weights=weights, n_neighbors=args.n_neighbors, strategy='weighted', alpha=args.alpha)
    hybrid_weighted.fit(train_df, items_df=items_df)
    hybrid_weighted.warm_cache(test_user_ids)
    result_hybrid_weighted = run_one(hybrid_weighted, train_df, test_df, args)

    print(f"\n[3/3] hybrid_cold_start (strategy=rrf), rrf_k={args.rrf_k})")
    hybrid_rrf = HybridColdStartRecommender(weights=weights, n_neighbors=args.n_neighbors, strategy='rrf', rrf_k=args.rrf_k)
    hybrid_rrf.fit(train_df, items_df=items_df)
    hybrid_rrf.warm_cache(test_user_ids)
    result_hybrid_rrf = run_one(hybrid_rrf, train_df, test_df, args)

    all_results = {
        "item_knn (baseline)": result_item_knn,
        f"hybrid weighted (alpha={args.alpha})": result_hybrid_weighted,
        f"hybrid rrf (rrf_k={args.rrf_k})": result_hybrid_rrf,
    }

    print("\n\nSummary table -- COLD")
    print()
    _print_table(all_results, segment='cold')

    print("\nSummary table -- WARM")
    print()
    _print_table(all_results, segment='warm')

def _print_table(all_results, segment):
    header = f"{'Model':<32} {'Precision':<10} {'Recall':<10} {'MAP':<10} {'NDCG':<10} {'n_users'}"
    print(header)
    for key, res in all_results.items():
        seg = res.get(segment, {})
        n_users = res.get(f"{segment}_users_count", 0)
        if not seg:
            print(f"{key:<32} ({segment} segment empty -- no {segment} users in this run)")
            continue
        print(
            f"{key:<32} "
            f"{seg.get('precision@k', 0):<10.4f} "
            f"{seg.get('recall@k', 0):<10.4f} "
            f"{seg.get('map@k', 0):<10.4f} "
            f"{seg.get('ndcg@k', 0):<10.4f} "
            f"{n_users}"
        )

if __name__ == '__main__':
    main()
