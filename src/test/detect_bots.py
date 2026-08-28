import argparse
import os
import numpy as np
import pandas as pd

from src.util.data_loading import load_user_event_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data.csv')
    parser.add_argument('--event-col', default='event_type')
    parser.add_argument('--time-col', default='timestamp')
    parser.add_argument('--user-col', default='client_id')
    parser.add_argument('--volume-percentile', type=float, default=99)
    parser.add_argument('--min-gap-seconds', type=float, default=0.5)
    parser.add_argument('--output', default='results/bot_user_ids.csv')
    
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'Loading data: {events_path}')
    df = load_user_event_data(events_path)
    df[args.time_col] = pd.to_datetime(df[args.time_col])

    bot_ids = set()
    reasons = {}

    print('\n=== CRITERION 1: VOLUME-BASED ===')
    for event_type in df[args.event_col].unique():
        counts = df[df[args.event_col] == event_type].groupby(args.user_col).size()
        threshold = np.percentile(counts, args.volume_percentile)
        flagged = counts[counts > threshold]
        print(f"  '{event_type}': %{args.volume_percentile} percentile threshold = {threshold:.1f} "
              f"-> {len(flagged)} users exceed this threshold")
        for uid, cnt in flagged.items():
            bot_ids.add(uid)
            reasons.setdefault(uid, []).append(f"{event_type}_count={cnt} (threshold={threshold:.0f})")

    print(f'\n=== CRITERION 2: {args.min_gap_seconds}-SECOND RULE ===')
    for event_type in df[args.event_col].unique():
        sub = df[df[args.event_col] == event_type].sort_values([args.user_col, args.time_col]).copy()
        sub['gap_sec'] = sub.groupby(args.user_col)[args.time_col].diff().dt.total_seconds()
        violators = sub[sub['gap_sec'] < args.min_gap_seconds][args.user_col].unique()
        print(f"  '{event_type}': {len(violators)} users repeated at least once within less than {args.min_gap_seconds}s")
        for uid in violators:
            bot_ids.add(uid)
            reasons.setdefault(uid, []).append(f"{event_type}: violated the {args.min_gap_seconds}s rule")

    total_users = df[args.user_col].nunique()
    affected_rows = df[df[args.user_col].isin(bot_ids)]
    print(f"\n=== SUMMARY ===\n total users flagged as bots: {len(bot_ids)} (%{len(bot_ids)/total_users*100:.3f})")
    print(f" total rows produced by these users: {len(affected_rows)} (%{len(affected_rows)/len(df)*100:.2f})")

    out_rows = [{'client_id': uid, 'reasons': '; '.join(reasons[uid])} for uid in bot_ids]
    out_df = pd.DataFrame(out_rows)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"\nBot user list saved: {args.output}")

if __name__ == '__main__':
    main()
