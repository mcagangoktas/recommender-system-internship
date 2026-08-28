import argparse
import itertools
import os
import time

from .data_loading import load_user_event_data
from .evaluation import global_temporal_split, per_user_temporal_split, evaluate_model
from .experiment_log import log_experiment
from src.models.item_based_knn import ItemBasedKNNRecommender


def parse_args():
    parser = argparse.ArgumentParser(description='Item-Based KNN grid-search')
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--split-mode', choices=['per_user', 'global'], default='global')
    parser.add_argument('--test-ratio', type=float, default=0.2)
    parser.add_argument('--min-interactions', type=int, default=3)
    parser.add_argument('--log-path', default='results/experiment_log.csv', help='CSV file that each run\'s results are appended to')
    parser.add_argument('--click-weight', type=float, default=1.0)
    parser.add_argument('--purchase-weights', type=float, nargs='+', default=[1, 2, 3, 5, 8, 10])
    parser.add_argument('--n-neighbors-list', type=int, nargs='+', default=[20, 50, 80, 120, 160])
    parser.add_argument('--k-list', type=int, nargs='+', default=[10])
    return parser.parse_args()

def main():
    args = parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'[grid search] Loading data: {events_path}')
    events_df = load_user_event_data(events_path)

    print(f"[grid search] Splitting data (mode={args.split_mode})...")    
    if args.split_mode == 'global':
        train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    else:
        train_df, test_df = per_user_temporal_split(
            events_df, test_ratio=args.test_ratio, min_interactions=args.min_interactions
        )
    print(f'[main] Train: {len(train_df)} rows | Test: {len(test_df)} rows')

    combinations = list(itertools.product(args.purchase_weights, args.n_neighbors_list, args.k_list))
    print(f'[grid search] {len(combinations)} combinations will be tried in total.\n')


    results = []
    for i, (purchase_weight, n_neighbors, k) in enumerate(combinations, start=1):
        weights = {'click': args.click_weight, 'purchase': purchase_weight}
        print(f"[{i}/{len(combinations)}] purchase_weight={purchase_weight}, n_neighbors={n_neighbors}, k={k}")

        model = ItemBasedKNNRecommender(n_neighbors=n_neighbors, weights=weights)

        fit_start = time.time()
        model.fit(train_df)
        fit_seconds = time.time() - fit_start

        eval_start = time.time()
        scores = evaluate_model(
            recommend_fn=lambda user_id: model.recommend(user_id, k=k),
            test_df=test_df,
            k=k,
        )
        eval_seconds = time.time() - eval_start

        print(f'    -> {scores} | fit={fit_seconds:.2f}s eval={eval_seconds:.2f}s\n')

        log_row = {
            'run_timestamp': time.strftime("%Y-%m-%dT%H:%M:%S"),
            'model': 'item_knn',
            'click_weight': args.click_weight,
            'purchase_weight': purchase_weight,
            'n_neighbors': n_neighbors,
            'k': k,
            'split_mode': args.split_mode,
            'test_ratio': args.test_ratio,
            'min_interactions': args.min_interactions if args.split_mode == 'per_user' else 'n/a',
            'train_rows': len(train_df),
            'test_rows': len(test_df),
            **{metric: round(value, 4) for metric, value in scores.items()},
            'fit_time_sec': round(fit_seconds, 2),
            'evaluate_time_sec': round(eval_seconds, 2),
            'total_time_sec': round(fit_seconds + eval_seconds, 2),
        }
        log_experiment(args.log_path, log_row)
        results.append((purchase_weight, n_neighbors, k, scores))
    
    best = max(results, key=lambda r: r[3]['ndcg@k'])
    print("=== BEST COMBINATION (by NDCG@k)")
    print(f'purchase_weight={best[0]}, n_neighbors={best[1]}, k={best[2]}')
    print(f'Scores: {best[3]}')
    print(f'\nFor all results: {args.log_path}')

if __name__ == '__main__':
    main()
