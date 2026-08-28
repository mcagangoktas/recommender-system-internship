import pandas as pd
import html


def clean_text_column(series, extra_patterns=None):
    cleaned = (series.astype(str)
               .apply(html.unescape)
               .str.replace(r"<[^>]+>", " ", regex=True)
    )
    if extra_patterns:
        for pattern in extra_patterns:
            cleaned = cleaned.str.replace(pattern, " ", regex=True)
    cleaned = cleaned.str.replace(r"\s+", " ", regex=True).str.strip()
    return cleaned

def inspect_pattern_matches(df, col, pattern, sample_n=10):
    mask = df[col].astype(str).str.contains(pattern, regex=True, na=False)
    matches = df.loc[mask, col]
    print(f"Found {mask.sum()} rows matching pattern '{pattern}' ({100*mask.sum()/len(df):.2f}% of {len(df)} total rows).")
    print(f'Examples:\n{matches.head(sample_n).tolist()}')
    return matches

def load_item_data(path):
    df = pd.read_csv(path)
    
    text_cols = df.select_dtypes(include='object').columns
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()
    
    return df

def inspect_non_positive_ids(df, id_col='item_id'):
    bad_rows = df[df[id_col] <= 0]
    print(f'Total of {len(bad_rows)} rows with {id_col} <= 0.')
    print("Value distribution:")
    print(bad_rows[id_col].value_counts())
    return bad_rows[id_col].value_counts()

def inspect_orphan_item_impact(items_df, events_df, item_id_col='item_id'):
    known_items = set(items_df[item_id_col])
    orphan_mask = ~events_df[item_id_col].isin(known_items)
    n_orphan_rows = orphan_mask.sum()
    pct = 100 * n_orphan_rows / len(events_df)
    print(f"Total interaction rows belonging to orphan items: {n_orphan_rows} "
          f"({pct:.2f}% of the whole dataset)")
    if pct < 1:
        print('Ratio is very low, safe to drop these rows')
    else:
        print("Ratio is significant, should investigate why these items are missing before dropping them")

def load_user_event_data(path):
    df = pd.read_csv(path, dtype={'search_id':str}, low_memory=False)

    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, format='mixed', errors='coerce')
        n_bad = df['timestamp'].isna().sum()
        if n_bad > 0:
            print(f'[warning] found {n_bad} rows in the timestamp column that could not be parsed')
    
    missing_search_id = df['search_id'].isna().sum()
    if missing_search_id > 0:
        df['search_id'] = df['search_id'].fillna('unknown')
        print(f"[data cleaning] filled {missing_search_id} missing values in the search_id column with 'unknown'.")

    return df

def filter_invalid_events(events_df, items_df, item_id_col='item_id'):
    before = len(events_df)

    df = events_df[events_df[item_id_col] > 0].copy()
    dropped_non_positive = before - len(df)

    known_items = set(items_df[item_id_col])
    df = df[df[item_id_col].isin(known_items)].copy()
    dropped_orphan = before - dropped_non_positive - len(df)

    print(f"[filter] dropped {dropped_non_positive} rows with item_id<=0.")
    print(f"[filter] dropped {dropped_orphan} rows with an orphan item_id.")
    print(f"[filter] remaining row count: {len(df)} (starting: {before})")

    return df.reset_index(drop=True)

def data_quality_report(items_df, events_df, item_id_col='item_id', event_type_col='event_type', valid_event_types={'click', 'purchase'}):
    report = {}

    # 1) Fully duplicated rows
    dup_items = items_df.duplicated().sum()
    dup_events = events_df.duplicated().sum()
    report['duplicate_rows_items'] = int(dup_items)
    report['duplicate_rows_events'] = int(dup_events)

    # 2) item_id should be unique within item information
    if item_id_col in items_df.columns:
        dup_items_ids = items_df[item_id_col].duplicated().sum()
        report['duplicate_item_ids'] = int(dup_items_ids)
    
    # 3) Referential integrity: item id in events that doesn't exist in items
    if item_id_col in items_df.columns and item_id_col in events_df.columns:
        known_items = set(items_df[item_id_col])
        event_items = set(events_df[item_id_col])
        orphan_items = event_items - known_items
        report['orphan_item_ids_count'] = len(orphan_items)
        report['orphan_item_ids_sample'] = list(orphan_items)[:10]
        if orphan_items:
            print(f"  Example: {list(orphan_items)[:10]}")
        
    # 4) Unexpected value in event_type
    if event_type_col in events_df.columns:
        unexpected = set(events_df[event_type_col].dropna().unique()) - set(valid_event_types)
        report['unexpected_event_types'] = list(unexpected)
    
    # 5) Negative / zero id check
    for col in [item_id_col]:
        if col in events_df.columns and pd.api.types.is_numeric_dtype(events_df[col]):
            bad = (events_df[col] <= 0).sum()
            report[f"non_positive_{col}"] = int(bad)
            if bad > 0:
                print(f"[warning] {bad} rows in events have {col} <= 0")

    # 6) Leading/trailing whitespace in text columns
    text_cols = items_df.select_dtypes(include='object').columns
    for col in text_cols:
        stripped_diff = (items_df[col].astype(str).str.strip() != items_df[col].astype(str)).sum()
        if stripped_diff > 0:
            print(f"[items] found {stripped_diff} values with leading/trailing whitespace in column '{col}'.")
            report[f"whitespace_issue_{col}"] = int(stripped_diff)
        
    # 7) Timestamp range (to make it easier to spot implausible dates)
    if 'timestamp' in events_df.columns:
        print(f"[events] timestamp range: {events_df['timestamp'].min()} -> {events_df['timestamp'].max()}")
    
    return report
        
    
