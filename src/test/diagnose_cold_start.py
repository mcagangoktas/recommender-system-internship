import argparse
import os
import numpy as np
import pandas as pd

from src.util.data_loading import load_user_event_data
from src.util.evaluation import global_temporal_split, evaluate_model
from src.models.item_based_knn import ItemBasedKNNRecommender

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--test-ratio', type=float, default=0.2)
    parser.add_argument('--cold-threshold', type=int, default=5)
    parser.add_argument('--purchase-weight', type=float, default=3.0)
    parser.add_argument('--n-neighbors', type=int, default=80)
    parser.add_argument('--k', type=int, default=10, help='Top-K used for evaluation')
    parser.add_argument('--item-col', default='item_id')
    parser.add_argument('--user-col', default='client_id')
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'Loading data: {events_path}')
    events_df = load_user_event_data(events_path)
        
    train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    print(f"Train {len(train_df)} Test {len(test_df)}")

    item_counts = train_df[args.item_col].value_counts()
    print("\n--- DISTRIBUTION OF ITEM INTERACTION COUNTS IN TRAIN ---")
    print(f"  total item count : {len(item_counts)}")
    print(f"  mean interactions : {item_counts.mean():.1f}")
    print(f"  median             : {item_counts.median():.1f}")
    for thr in [1,3,5,10,20]:
        pct = (item_counts < thr).mean() * 100
        print(f"  share of items with fewer than {thr} interactions: %{pct:.2f}")

    cold_items = set(item_counts[item_counts < args.cold_threshold].index)
    warm_items = set(item_counts.index) - cold_items
    print(f"\n cold threshold={args.cold_threshold} -> {len(cold_items)} cold items, {len(warm_items)} warm items")

    is_cold_row = test_df[args.item_col].isin(cold_items)
    is_unseen_row = ~test_df[args.item_col].isin(item_counts.index)
    print(f"\n\nTotal test rows {len(test_df)}")
    print(f"Rows belonging to cold items {is_cold_row.sum()} (%{is_cold_row.mean()*100:.2f})")
    print(f"Not present in train at all {is_unseen_row.sum()} (%{is_unseen_row.mean()*100:.2f})")

    cold_test_df = test_df[is_cold_row].reset_index(drop=True)
    warm_test_df = test_df[~is_cold_row].reset_index(drop=True)

    print("\ntraining item_knn")
    weights = {'click': 1, 'purchase': args.purchase_weight}
    model = ItemBasedKNNRecommender(weights=weights, n_neighbors=args.n_neighbors, exclude_seen=True)
    model.fit(train_df, user_col=args.user_col, item_col=args.item_col)

    recommend_fn = lambda uid: model.recommend(uid, k=args.k)

    if len(cold_test_df) > 0:
        cold_result = evaluate_model(recommend_fn, cold_test_df, args.user_col, args.item_col, args.k)
        print(f" COLD (n={len(cold_test_df)}): {cold_result}")
    else:
        print("No COLD rows")

    
    if len(warm_test_df) > 0:
        warm_result = evaluate_model(recommend_fn, warm_test_df, args.user_col, args.item_col, args.k)
        print(f" WARM (n={len(warm_test_df)}): {warm_result}")
    else:
        print("No WARM rows")

if __name__ == '__main__':
    main()
