import argparse
import os
import numpy as np
import pandas as pd

from src.util.data_loading import load_user_event_data

def summarize_user(group, time_col):
    times = group[time_col].sort_values()
    gaps_seconds = times.diff().dt.total_seconds().dropna()
    if len(gaps_seconds) == 0:
        return {"n_events": len(group), "median_gap_sec": None, "min_gap_sec": None, "pct_under_1sec": None}
    return {
        "n_events": len(group), 
        "median_gap_sec": gaps_seconds.median(), 
        "min_gap_sec": gaps_seconds.min(), 
        "pct_under_1sec": (gaps_seconds < 1.0).mean() * 100,
        "pct_under_5sec": (gaps_seconds < 5.0).mean() * 100,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--user-col', default='client_id')
    parser.add_argument('--event-col', default='event_type')
    parser.add_argument('--time-col', default='timestamp')
    parser.add_argument('--top-n', type=int, default=15)
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'Loading data: {events_path}')
    df = load_user_event_data(events_path)
    df[args.time_col] = pd.to_datetime(df[args.time_col])

    for event_type in df[args.event_col].unique():
        sub = df[df[args.event_col] == event_type]
        counts = sub.groupby(args.user_col).size().sort_values(ascending=False)
        top_users = counts.head(args.top_n).index

        print(f"\n=== TOP {args.top_n} USERS BY {event_type} COUNT ===")
        rows = []
        for uid in top_users:
            user_events = sub[sub[args.user_col] == uid]
            stats = summarize_user(user_events, args.time_col)
            stats[args.user_col] = uid
            rows.append(stats)

        result_df = pd.DataFrame(rows)[[args.user_col, 'n_events', 'median_gap_sec', 'min_gap_sec', 'pct_under_1sec', 'pct_under_5sec']]
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 150)
        print(result_df.to_string(index=False))

if __name__ == '__main__':
    main()
