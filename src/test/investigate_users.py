import argparse
import os
import numpy as np
import pandas as pd

from src.util.data_loading import load_user_event_data
from src.util.evaluation import per_user_temporal_split

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--item-col', default='item_id')
    parser.add_argument('--user-col', default='client_id')
    parser.add_argument('--event-col', default='event_type')
    parser.add_argument('--time-col', default='timestamp')
    parser.add_argument('--min-interactions', type=int, default=3)
    parser.add_argument('--bot-events-per-minute', type=float, default=5.0)
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'Loading data: {events_path}')
    df = load_user_event_data(events_path)
    print(f"Total rows {len(df)} | Total users {df[args.user_col].nunique()}")

    user_counts = df.groupby(args.user_col).size()
    print("DISTRIBUTION OF TOTAL INTERACTIONS PER USER")
    print(f" mean {user_counts.mean():.1f} | median: {user_counts.median():.1f} | max: {user_counts.max()}")
    for pct in [50, 90, 95, 99, 99.9]:
        print(f" %{pct} percentile: {np.percentile(user_counts, pct):.1f}")

    if args.event_col in df.columns:
        pivot = df.groupby([args.user_col, args.event_col]).size().unstack(fill_value=0)
        print("\nUSER DISTRIBUTION BY EVENT TYPE")
        for col in pivot.columns:
            zero_pct = (pivot[col] == 0).mean()*100
            print(f" share of users who never did '{col}': %{zero_pct:.2f}")
            print(f" for '{col}' max: {pivot[col].max()}, 99th percentile: {np.percentile(pivot[col], 99):.1f}")

    print("POSSIBLE BOT DETECTION")
    df[args.time_col] = pd.to_datetime(df[args.time_col])
    span = df.groupby(args.user_col)[args.time_col].agg(['min', 'max'])
    span['n_events'] = user_counts
    span['duration_minutes'] = (span['max'] - span['min']).dt.total_seconds() / 60.0
    span['duration_minutes'] = span['duration_minutes'].replace(0, 1.0) 
    span['events_per_minute'] = span['n_events'] / span['duration_minutes']

    bot_candidates = span[span['events_per_minute'] > args.bot_events_per_minute]
    print(f"  number of possible bot users (>{args.bot_events_per_minute} events/minute): {len(bot_candidates)} "
          f"(%{len(bot_candidates)/len(span)*100:.3f} of total users)")
    print(f"  total rows produced by these users: {bot_candidates['n_events'].sum()} "
          f"(%{bot_candidates['n_events'].sum()/len(df)*100:.2f} of total rows)")
    if len(bot_candidates) > 0:
        print(" example possible bot users (top 5):")
        print(bot_candidates.sort_values('events_per_minute', ascending=False).head(5))

    print(f"\n==== per_user_temporal_split COVERAGE CHECK (min_interactions={args.min_interactions}) ====")
    train_df, test_df = per_user_temporal_split(df, min_interactions=args.min_interactions)
    train_users = set(train_df[args.user_col].unique())
    test_users = set(test_df[args.user_col].unique())
    all_users = set(df[args.user_col].unique())

    only_train = all_users - test_users
    both = train_users & test_users
    print(f" total users {len(all_users)}")
    print(f" present in both train and test {len(both)} (%{len(both)/len(all_users)*100:.2f})")
    print(f" present ONLY in train (never enters test): {len(only_train)}"
          f"(%{len(only_train)/len(all_users)*100:.2f})")
    print(f" -> These users never make it into the test set because they fall below the min_interactions={args.min_interactions} threshold.")

if __name__ == '__main__':
    main()
    
         
