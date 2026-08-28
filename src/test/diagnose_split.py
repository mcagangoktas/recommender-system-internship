import argparse
import os

from src.util.data_loading import load_user_event_data
from src.util.evaluation import global_temporal_split, per_user_temporal_split, diagnose_repeat_interaction_leakage

def main():
    parser = argparse.ArgumentParser(description="Split repeat-interaction diagnostic script")
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--test-ratio', type=float, default=0.2)
    parser.add_argument('--min-interactions', type=int, default=3)
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f"[split] Loading data: {events_path}")
    events_df = load_user_event_data(events_path)

    print('=' * 60, "GLOBAL TEMPORAL SPLIT", '=' * 60)
    train_g, test_g = global_temporal_split(events_df, test_ratio=args.test_ratio)
    print(f"Train: {len(train_g)} | Test: {len(test_g)}\n")
    result_global = diagnose_repeat_interaction_leakage(train_g, test_g)

    print('=' * 60, "PER-USER TEMPORAL SPLIT", '=' * 60)
    train_u, test_u = per_user_temporal_split(
        events_df, test_ratio=args.test_ratio, min_interactions=args.min_interactions
    )
    print(f"Train: {len(train_u)} | Test: {len(test_u)}\n")
    result_user = diagnose_repeat_interaction_leakage(train_u, test_u)

    print('=' * 60, "COMPARISON", '=' * 60)
    print(f"{'Split Mode':<15} {'Affected Rows %':<20} {'Affected Users %'}")
    print(f"{'global':<15} {result_global['test_rows_affected_pct']:<20.2f} {result_global['test_users_affected_pct']:.2f}")
    print(f"{'per_user':<15} {result_user['test_rows_affected_pct']:<20.2f} {result_user['test_users_affected_pct']:.2f}")

if __name__ == '__main__':
    main()
