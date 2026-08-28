import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def leave_last_item_out_split(df, user_col='client_id', item_col='item_id', time_col='timestamp'):
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])

    n_distinct_items = df.groupby(user_col)[item_col].transform('nunique')
    item_last_time = df.groupby([user_col, item_col])[time_col].transform('max')
    user_last_time = df.groupby(user_col)[time_col].transform('max')
    is_test_row = (item_last_time == user_last_time) & (n_distinct_items >= 2)

    test_df = df[is_test_row].reset_index(drop=True)
    train_df = df[~is_test_row].reset_index(drop=True)
    return train_df, test_df


def leave_last_n_events_out_split(df, user_col='client_id', item_col='item_id', event_col='event_type', time_col='timestamp', n_per_event_type=None):
    if n_per_event_type is None:
        n_per_event_type = {'click': 2, 'purchase': 3}
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([user_col, event_col, time_col])
    df["_rank_desc"] = df.groupby([user_col, event_col])[time_col].rank(method='first', ascending=False)

    def _threshold(event_type):
        return n_per_event_type.get(event_type, 0)

    df["_n_threshold"] = df[event_col].map(_threshold)
    is_test_row = df['_rank_desc'] <= df["_n_threshold"]

    test_df_raw = df[is_test_row]
    train_df_raw = df[~is_test_row]

    test_user_item_pairs = set(zip(test_df_raw[user_col], test_df_raw[item_col]))
    train_pairs = list(zip(train_df_raw[user_col], train_df_raw[item_col]))
    keep_mask = [pair not in test_user_item_pairs for pair in train_pairs]
    train_df = train_df_raw[keep_mask].drop(columns=["_rank_desc", "_n_threshold"]).reset_index(drop=True)
    test_df = test_df_raw.drop(columns=["_rank_desc", "_n_threshold"]).reset_index(drop=True)

    removed_for_leakage = len(train_df_raw) - len(train_df)
    print(f" [leave_last_n_events_out] removed {removed_for_leakage} rows from train for leakage protection (overlapped with an item in test)")

    return train_df, test_df



def per_user_temporal_split(df, user_col='client_id', time_col='timestamp', test_ratio=0.2, min_interactions=3):
    df = df.sort_values(time_col)
    train_parts, test_parts = [], []

    for _, group in df.groupby(user_col):
        n = len(group)
        if n < min_interactions:
            train_parts.append(group)
            continue
    
        cutoff = max(1, int(np.floor(n * (1 - test_ratio))))
        train_parts.append(group.iloc[:cutoff])
        test_parts.append(group.iloc[cutoff:])

    train_df = pd.concat(train_parts).reset_index(drop=True)
    test_df = pd.concat(test_parts).reset_index(drop=True) if test_parts else pd.DataFrame(columns=df.columns)
    return train_df, test_df


def global_temporal_split(df, time_col='timestamp', test_ratio=0.2):
    # ----
    # valid_users = (
    #     df['client_id']
    #     .value_counts()
    #     .loc[lambda x: x>= 20]
    #     .index
    # )

    # df = df[df['client_id'].isin(valid_users)]
    # ----
    df = df.sort_values(time_col)

    cutoff_idx = int(np.floor(len(df) * (1 - test_ratio)))
    cutoff_time = df.iloc[cutoff_idx][time_col]

    train_df = df[df[time_col] < cutoff_time].reset_index(drop=True)
    test_df = df[df[time_col] >= cutoff_time].reset_index(drop=True)
    return train_df, test_df


def global_split_no_item_leakage(df, item_col='item_id', time_col='timestamp', test_ratio=0.2):
    train_df, test_df_raw = global_temporal_split(df, time_col=time_col, test_ratio=test_ratio)
    train_items = set(train_df[item_col].unique())
    before = len(test_df_raw)
    test_df = test_df_raw[~test_df_raw[item_col].isin(train_items)].reset_index(drop=True)
    removed = before - len(test_df)

    print(f" [global_split_no_leakage] rows removed from test (item also present in train): {removed} (%{removed/before*100:.2f})")
    return train_df, test_df


def build_interaction_matrix(df, user_col='client_id', item_col='item_id', event_col='event_type', 
                             weights=None, user_index=None, item_index=None):
    if weights is None:
        weights = {'click': 1, 'purchase': 5}

    if user_index is None:
        user_index = {u: i for i, u in enumerate(df[user_col].unique())}
    if item_index is None:
        item_index = {it: i for i, it in enumerate(df[item_col].unique())}
    
    df = df[df[user_col].isin(user_index) & df[item_col].isin(item_index)].copy()

    rows = df[user_col].map(user_index).values
    cols = df[item_col].map(item_index).values
    vals = df[event_col].map(weights).fillna(0).values

    mat = csr_matrix(
        (vals, (rows, cols)),
        shape=(len(user_index), len(item_index))
    )

    mat.sum_duplicates()
    return mat, user_index, item_index


# Ranking metrics
def precision_at_k(recommended, relevant, k):
    if k == 0:
        return 0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k

def recall_at_k(recommended, relevant, k):
    if not relevant:
        return 0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)

def capped_recall_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    denom = min(k, len(relevant))
    return hits / denom if denom > 0 else 0.0

def average_precision_at_k(recommended, relevant, k):
    if not relevant:
        return 0
    top_k = recommended[:k]
    score, hits = 0, 0
    for i, item in enumerate(top_k, start=1):
        if item in relevant:
            hits += 1
            score += hits / i
    return score / min(len(relevant), k)

def ndcg_at_k(recommended, relevant, k):
    top_k = recommended[:k]
    dcg = sum(1 / np.log2(i+2) for i, item in enumerate(top_k) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / np.log2(i+2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0


METRICS = {
    "precision@k": precision_at_k,
    "recall@k": recall_at_k,
    "capped_recall@k": capped_recall_at_k,
    "map@k": average_precision_at_k,
    "ndcg@k": ndcg_at_k
}


def evaluate_model(recommend_fn, test_df, user_col='client_id', item_col='item_id', k=10):
    results = {name: [] for name in METRICS}
    grouped = test_df.groupby(user_col)[item_col].apply(set)

    for user_id, relevant_items in grouped.items():
        recommended = recommend_fn(user_id)
        for name, fn in METRICS.items():
            results[name].append(fn(recommended, relevant_items, k))
    
    return {name: float(np.mean(scores)) if scores else 0.0 for name, scores in results.items()}

def diagnose_repeat_interaction_leakage(train_df, test_df, user_col='client_id', item_col='item_id'):
    train_pairs = set(zip(train_df[user_col], train_df[item_col]))
    test_pairs_series = list(zip(test_df[user_col], test_df[item_col]))

    repeat_mask = [pair in train_pairs for pair in test_pairs_series]
    n_repeat_rows = sum(repeat_mask)

    repeat_users = {test_pairs_series[i][0] for i, is_repeat in enumerate(repeat_mask) if is_repeat}
    test_users = set(test_df[user_col].unique())

    result = {
        'repeat_pairs_count': n_repeat_rows,
        'test_rows_total': len(test_df),
        'test_rows_affected_pct': 100 * n_repeat_rows / len(test_df) if len(test_df) > 0 else 0.0,
        'test_users_affected_count': len(repeat_users),
        'test_users_total': len(test_users),
        'test_users_affected_pct': 100 * len(repeat_users) / len(test_users) if test_users else 0.0,        
    }

    print(f"[diagnostic] Repeated (user, item) pairs between train and test: {result['repeat_pairs_count']}")
    print(f"[diagnostic] These pairs make up %{result['test_rows_affected_pct']:.2f} of test rows "
          f"({result['repeat_pairs_count']}/{result['test_rows_total']})")
    print(f"[diagnostic] Affected user ratio: %{result['test_users_affected_pct']:.2f} "
          f"({result['test_users_affected_count']}/{result['test_users_total']})")
    
    return result

def evaluate_cold_vs_warm_users(recommend_fn, train_df, test_df, user_col='client_id', item_col='item_id', k=10, cold_threshold=5):
    train_counts = train_df.groupby(user_col).size()
    test_user_ids = test_df[user_col].unique()

    cold_users = {uid for uid in test_user_ids if train_counts.get(uid, 0) < cold_threshold}
    warm_users = set(test_user_ids) - cold_users

    cold_df = test_df[test_df[user_col].isin(cold_users)]
    warm_df = test_df[test_df[user_col].isin(warm_users)]

    n_test_users = len(test_user_ids)
    cold_pct = 100 * len(cold_users) / n_test_users if n_test_users > 0 else 0.0

    result = {
        "cold": evaluate_model(recommend_fn, cold_df, user_col, item_col, k) if len(cold_df) > 0 else {},
        "warm": evaluate_model(recommend_fn, warm_df, user_col, item_col, k) if len(warm_df) > 0 else {},
        "cold_threshold": cold_threshold,
        "cold_users_count": len(cold_users),
        "warm_users_count": len(warm_users),
        "cold_users_pct": round(cold_pct, 2),
    }

    print(f"[cold/warm] cold_threshold={cold_threshold} (< {cold_threshold} interactions in train -> cold)")
    print(f"[cold/warm] cold users: {result['cold_users_count']} (%{cold_pct:.1f}) | warm users: {result['warm_users_count']}")
    print(f"[cold/warm] cold: {result['cold']}")
    print(f"[cold/warm] warm: {result['warm']}")

    return result

def evaluate_item_coldstart(recommend_fn, train_df, test_df, user_col='client_id', item_col='item_id', k=10, item_cold_threshold=5):
    item_train_counts = train_df.groupby(item_col).size()

    recommend_cache = {}
    hits = []
    is_cold_row = []

    for row in test_df.itertuples(index=False):
        user_id = getattr(row, user_col)
        item_id = getattr(row, item_col)

        if user_id not in recommend_cache:
            recommend_cache[user_id] = set(recommend_fn(user_id)[:k])

        hits.append(1 if item_id in recommend_cache[user_id] else 0)
        is_cold_row.append(item_train_counts.get(item_id, 0) < item_cold_threshold)

    hits_arr = np.array(hits)
    is_cold_arr = np.array(is_cold_row)

    n_cold_rows = int(is_cold_arr.sum())
    n_warm_rows = int((~is_cold_arr).sum())

    result = {
        "cold_hit_rate@k": float(hits_arr[is_cold_arr].mean()) if n_cold_rows > 0 else 0.0,
        "warm_hit_rate@k": float(hits_arr[~is_cold_arr].mean()) if n_warm_rows > 0 else 0.0,
        "item_cold_threshold": item_cold_threshold,
        "n_cold_rows": n_cold_rows,
        "n_warm_rows": n_warm_rows,
        "cold_rows_pct": round(100 * n_cold_rows / len(hits_arr), 2) if len(hits_arr) > 0 else 0.0,
    }

    print(f"[item cold/warm] item_cold_threshold={item_cold_threshold} "
          f"(< {item_cold_threshold} interactions in train -> cold item)")
    print(f"[item cold/warm] cold rows: {n_cold_rows} (%{result['cold_rows_pct']:.1f}) "
          f"| warm rows: {n_warm_rows}")
    print(f"[item cold/warm] cold hit_rate@{k} : {result['cold_hit_rate@k']:.4f}")
    print(f"[item cold/warm] warm hit_rate@{k} : {result['warm_hit_rate@k']:.4f}")

    return result

def split_novel_repeat_test(train_df, test_df, user_col='client_id', item_col='item_id'):
    train_pairs = set(zip(train_df[user_col], train_df[item_col]))
    is_repeat = [(u, i) in train_pairs for u, i in zip(test_df[user_col], test_df[item_col])]
    is_repeat = pd.Series(is_repeat, index=test_df.index)

    novel_df = test_df[~is_repeat].reset_index(drop=True)
    repeat_df = test_df[is_repeat].reset_index(drop=True)
    return novel_df, repeat_df

def evaluate_novel_vs_repeat(recommend_fn, train_df, test_df, user_col='client_id', item_col='item_id', k=10):
    novel_df, repeat_df = split_novel_repeat_test(train_df, test_df, user_col, item_col)

    result = {
        'overall': evaluate_model(recommend_fn, test_df, user_col, item_col, k),
        'novel_only': evaluate_model(recommend_fn, novel_df, user_col, item_col, k) if len(novel_df) > 0 else {},
        'repeat_only': evaluate_model(recommend_fn, repeat_df, user_col, item_col, k) if len(repeat_df) > 0 else {},
        'novel_rows': len(novel_df),
        'repeat_rows': len(repeat_df),
    }

    print(f"[novel/repeat] test rows -> novel: {len(novel_df)}, repeat: {len(repeat_df)}")
    print(f"[novel/repeat] overall: {result['overall']}")
    print(f"[novel/repeat] novel_only: {result['novel_only']}")
    print(f"[novel/repeat] repeat_only: {result['repeat_only']}")

    return result
