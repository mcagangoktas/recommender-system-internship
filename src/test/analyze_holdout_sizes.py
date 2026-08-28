import argparse
import os
import numpy as np
import pandas as pd

from src.util.data_loading import load_user_event_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--event-col', default='event_type')
    parser.add_argument('--user-col', default='client_id')
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'Loading data: {events_path}')
    df = load_user_event_data(events_path)
    total_users = df[args.user_col].nunique()

    pivot = df.groupby([args.user_col, args.event_col]).size().unstack(fill_value=0)
    print(f"\n=== Distribution of event count per user, total: {total_users} users ===")
    for col in pivot.columns:
        counts = pivot[col]
        print(f"\n '{col}':")
        print(f"    mean: {counts.mean():.2f} | median: {counts.median():.1f}")
        for pct in [50, 75, 90, 95, 99]:
            print(f"%{pct} percentile: {np.percentile(counts, pct):.1f}")
        print(f"     users with 0: %({(counts==0).mean()*100:.2f})")

    print(f"\n=== impact of candidate holdout values ===")
    candidates = [
        {'click': 1, 'purchase':1},
        {'click': 2, 'purchase':1},
        {'click': 3, 'purchase':1},
        {'click': 2, 'purchase':2},
        {'click': 5, 'purchase':2},
    ]
    for cand in candidates:
        n_click, n_purchase = cand["click"], cand['purchase']
        remaining_click = (pivot.get('click', 0) - n_click).clip(lower=0)
        used_click = pivot.get('click', pd.Series(0, index=pivot.index)).clip(upper=n_click)
        train_click_left = pivot.get('click', pd.Series(0, index=pivot.index)) - used_click
        train_click_left = (pivot.get('click', pd.Series(0, index=pivot.index)) - n_click).clip(lower=0)
        train_purchase_left = (pivot.get('purchase', pd.Series(0, index=pivot.index)) - n_purchase).clip(lower=0)
        train_total_left = train_click_left + train_purchase_left
        n_empty_train = (train_total_left == 0).sum()
        n_contributes_test = ((pivot.get('click', 0) > 0) | (pivot.get('purchase', 0) > 0)).sum()

        print(f"\n n_click={n_click}, n_purchase={n_purchase}")
        print(f"    users left with an empty train: {n_empty_train} (%{n_empty_train/total_users*100:.2f})")
        print(f"    mean events left in train per user: {train_total_left.mean():.2f}")

if __name__ == '__main__':
    main()



