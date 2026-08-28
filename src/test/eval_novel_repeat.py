import argparse
import os

from src.util.data_loading import load_user_event_data
from src.util.evaluation import per_user_temporal_split, global_temporal_split, evaluate_novel_vs_repeat
from src.models.item_based_knn import ItemBasedKNNRecommender

def run_one(events_df, split_mode, exclude_seen, args):
    if split_mode == 'global':
        train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    else:
        train_df, test_df = per_user_temporal_split(events_df, test_ratio=args.test_ratio, min_interactions=args.min_interactions)
    print(f"Train {len(train_df)} Test {len(test_df)}")

    weights = {'click': args.click_weight, 'purchase': args.purchase_weight}
    model = ItemBasedKNNRecommender(weights=weights, n_neighbors=args.n_neighbors, exclude_seen=exclude_seen)
    model.fit(train_df)

    result = evaluate_novel_vs_repeat(recommend_fn=lambda uid: model.recommend(uid, k=args.k), train_df=train_df, test_df=test_df, k=args.k)
    return result

def main():
    parser = argparse.ArgumentParser(description="Novel vs repeat metric comparison (Item-Based KNN)")
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--k', type=int, default=10, help='Top-K used for evaluation')
    parser.add_argument('--test-ratio', type=float, default=0.2)
    parser.add_argument('--min-interactions', type=int, default=3)
    parser.add_argument('--click-weight', type=float, default=1.0)
    parser.add_argument('--purchase-weight', type=float, default=3.0)
    parser.add_argument('--n-neighbors', type=int, default=80, help='Number of neighbors for Item/User-Based KNN.')
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'[novel repeat] Loading data: {events_path}')
    events_df = load_user_event_data(events_path)

    all_results = {}
    for split_mode in ['global', 'per_user']:
        for exclude_seen in [True, False]:
            key = f"{split_mode}_exclude_seen={exclude_seen}"
            all_results[key] = run_one(events_df, split_mode, exclude_seen, args)

    print('\n\n')
    header = f"{'Combination:<28'} {'Precision':<10} {'Recall':<10} {'MAP':<10} {'NDCG':<10} {'novel_rows'}"
    print(header)
    for key, res in all_results.items():
        novel = res.get('novel_only', {})
        if not novel:
            print(f"{key:<28} (novel_only empty -- no novel rows in the test set)")
            continue
        print(
            f"{key:<28} "
            f"{novel.get('precision@k', 0):<10.4f}"
            f"{novel.get('recall@k', 0):<10.4f}"
            f"{novel.get('map@k', 0):<10.4f}"
            f"{novel.get('ndcg@k', 0):<10.4f}"
            f"{res['novel_rows']}"
        )

if __name__ == '__main__':
    main()
