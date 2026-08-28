import argparse
import os
import numpy as np
from src.util.data_loading import load_user_event_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--item-col', default='item_id')
    parser.add_argument('--user-col', default='client_id')
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'Loading data: {events_path}')
    df = load_user_event_data(events_path)

    distinct_items = df.groupby(args.user_col)[args.item_col].nunique()
    total_users = len(distinct_items)

    print(f"\nTotal users: {total_users}")
    print(f"\nMean: {distinct_items.mean():.2f} | median: {distinct_items.median():.1f}")

    for thr in [1, 2, 3, 5]:
        n_below = (distinct_items < thr).sum()
        n_at_least = (distinct_items >= thr).sum()
        print(f" interacted with fewer than {thr} distinct items: {n_below} (%{n_below/total_users*100:.2f}) | interacted with {thr}+ distinct items: {n_at_least} (%{n_at_least/total_users*100:.2f})")

    only_one = (distinct_items==1).sum()
    print(f"Users who interacted with exactly 1 item: {only_one} (%{only_one/total_users*100:.2f})")
    print(f"Interacted with 2+ distinct items: {total_users-only_one}")

if __name__ == '__main__':
    main()
        
