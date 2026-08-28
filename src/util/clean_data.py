import argparse
import pandas as pd
import os

from .data_loading import (
    load_item_data, 
    load_user_event_data, 
    data_quality_report, 
    inspect_non_positive_ids, 
    inspect_orphan_item_impact, 
    inspect_pattern_matches,
    filter_invalid_events, 
    clean_text_column
)

def filter_bots(events, bot_ids_file, user_col='client_id'):
    bot_df = pd.read_csv(bot_ids_file)
    bot_ids = set(bot_df[user_col])
    before = len(events)
    events_clean = events[~events[user_col].isin(bot_ids)].reset_index(drop=True)
    removed = before - len(events_clean)
    print(f"  {len(bot_ids)} bot users removed -> {removed} rows dropped (%{removed/before*100:.2f})")
    return events_clean

def main():
    parser = argparse.ArgumentParser(description='Data quality check and cleaning')
    parser.add_argument('--data-path', required=True, help='Folder containing the data files')
    parser.add_argument('--extra-text-pattern', default=None, help='Additional regex pattern to clean from text columns')
    parser.add_argument('--bot-ids-file', default='results/bot_user_ids.csv')
    args = parser.parse_args()

    items_path = os.path.join(args.data_path, 'item_information.csv')
    events_path = os.path.join(args.data_path, 'user_event_data.csv')

    print(f'[1/7] Loading data')
    items = load_item_data(items_path)
    events = load_user_event_data(events_path)
    print(f'    items: {len(items)} rows | events: {len(events)} rows')

    print(f'\n[2/7] General data quality report:')
    data_quality_report(items, events)

    print(f'\n[3/7] Detailed inspection (to avoid deleting things blindly):')
    inspect_non_positive_ids(events)
    inspect_orphan_item_impact(items, events)

    print(f'\n[4/7] Filtering invalid rows (item_id<=0, orphan)...:')
    events_clean = filter_invalid_events(events, items)

    print(f'\n[5/7] Filtering bot users (detect_bots.py output)...')
    if os.path.exists(args.bot_ids_file):
        events_clean = filter_bots(events_clean, args.bot_ids_file)
    else:
        print(f"  WARNING: {args.bot_ids_file} not found, bot filtering step skipped.")

    print(f'\n[6/7] Cleaning text columns:')
    text_cols = items.select_dtypes(include=['object', 'string']).columns
    extra_patterns = [args.extra_text_pattern] if args.extra_text_pattern else None

    if args.extra_text_pattern:
        print(f"    Inspecting first: which columns does pattern '{args.extra_text_pattern}' match, and how many rows does it affect?")
        for col in text_cols:
            inspect_pattern_matches(items, col, args.extra_text_pattern)

    items_clean = items.copy()
    for col in text_cols:
        items_clean[col] = clean_text_column(items_clean[col], extra_patterns=extra_patterns)

    print(f'[7/7] Saving cleaned data...')
    items_out = os.path.join(args.data_path, 'item_information_clean.csv')
    events_out = os.path.join(args.data_path, 'user_event_data_clean.csv')
    items_clean.to_csv(items_out, index=False)
    events_clean.to_csv(events_out, index=False)
    print(f'    Saved: {items_out}')
    print(f'    Saved: {events_out}')

    print("=== SUMMARY ===")
    print(f'Items: {len(items)} --> {len(items_clean)} rows')
    print(f'Events: {len(events)} --> {len(events_clean)} rows')
    
    
if __name__ == '__main__':
    main()
