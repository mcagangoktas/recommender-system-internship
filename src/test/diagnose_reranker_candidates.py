"""
diagnose_reranker_candidates.py
--------------------------------
Separates why the Two-Stage Reranker scores Hit Rate@10 = 0.0 on item
cold-start into two possible causes: (1) the cold item never enters the
candidate pool (collab_scores ∪ content_scores) at all, or (2) it enters
the pool but LightGBM pushes it to the bottom (e.g. via item_popularity
dominance). Records per-row pool-entry and LightGBM rank percentile to
distinguish the two.

Usage:
    python -m src.test.diagnose_reranker_candidates --data-path ./data \
        --item-cold-threshold 5 --fit-user-sample-frac 0.3

Background + live monitoring (can take a while):
    nohup python -u -m src.test.diagnose_reranker_candidates \
        --data-path ./data --fit-user-sample-frac 0.3 \
        --max-cold-rows 3000 > diagnose_log.txt 2>&1 &
    tail -f diagnose_log.txt
"""

from __future__ import annotations
import argparse
import os
import threading
import time

import numpy as np

from main import MODEL_REGISTRY
from src.util.data_loading import load_user_event_data, load_item_data
from src.util.evaluation import global_temporal_split
from src.models.two_stage_reranker import _ranks_of, _build_feature_rows


def _heartbeat(stop_event: threading.Event, label: str, interval_sec: int = 30):
    start = time.time()
    while not stop_event.is_set():
        stop_event.wait(interval_sec)
        if not stop_event.is_set():
            elapsed_min = (time.time() - start) / 60
            print(f"      ... [{label}] still running, elapsed: {elapsed_min:.1f} min", flush=True)


def run_with_heartbeat(fn, label: str, interval_sec: int = 30):
    stop_event = threading.Event()
    t = threading.Thread(target=_heartbeat, args=(stop_event, label, interval_sec), daemon=True)
    t.start()
    start = time.time()
    try:
        result = fn()
    finally:
        stop_event.set()
        t.join(timeout=1)
    elapsed_min = (time.time() - start) / 60
    print(f"      [{label}] finished, total time: {elapsed_min:.1f} min", flush=True)
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Separates whether the cold item is lost in candidate generation or in reranking, for the reranker"
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--events-file", default="user_event_data_clean.csv")
    parser.add_argument("--items-file", default="item_information_clean.csv")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--item-cold-threshold", type=int, default=5,
                         help="Default is 5, to stay CONSISTENT with the other cold-start tests in the project.")
    parser.add_argument("--click-weight", type=float, default=1.0)
    parser.add_argument("--purchase-weight", type=float, default=3.0)
    # the reranker's own parameters -- SAME defaults as test_reranker_coldstart.py
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--n-candidates", type=int, default=50)
    parser.add_argument("--inner-test-ratio", type=float, default=0.2)
    parser.add_argument("--num-boost-round", type=int, default=100)
    parser.add_argument("--fit-user-sample-frac", type=float, default=1.0,
                         help="Fraction (0-1) of training users to sample for fit(), for speed.")
    parser.add_argument("--max-cold-rows", type=int, default=None,
                         help="Upper bound to speed things up if there are too many cold rows "
                              "(slow, since each row re-runs candidate generation) -- sampled randomly.")
    return parser.parse_args()


def _diagnose(rows_df, model, label: str):
    """For each row, checks whether the true item entered the candidate
    pool (in_pool, via_collab, via_content) and, if so, its LightGBM rank
    percentile among the pool (0.0 = best, 1.0 = worst)."""
    n = len(rows_df)
    print(f"\n  [{label}] {n:,} rows to process...", flush=True)
    in_pool_flags, via_collab_flags, via_content_flags = [], [], []
    lgbm_percentiles = []
    t0 = time.time()

    for i, row in enumerate(rows_df.itertuples(index=False)):
        uid = row.client_id
        true_item = row.item_id

        # EXACTLY the same candidate generation step as recommend_scores()
        # in two_stage_reranker.py -- via the serve models (_collab, _content).
        collab_scores = dict(model._collab.recommend_scores(uid, k=model.n_candidates))
        content_scores = dict(model._content.recommend_scores(uid, k=model.n_candidates))
        candidate_items = list(set(collab_scores) | set(content_scores))

        in_pool = true_item in candidate_items
        in_pool_flags.append(in_pool)
        via_collab_flags.append(true_item in collab_scores)
        via_content_flags.append(true_item in content_scores)

        if in_pool and len(candidate_items) > 1:
            collab_ranks = _ranks_of(collab_scores)
            content_ranks = _ranks_of(content_scores)
            X = _build_feature_rows(
                candidate_items, collab_scores, content_scores,
                collab_ranks, content_ranks, model._item_pop, model.n_candidates,
            )[:, model._feature_idx]
            preds = model.reranker.predict(X)
            order = np.argsort(-preds)  # descending
            true_pos = candidate_items.index(true_item)
            lgbm_rank = int(np.where(order == true_pos)[0][0])
            lgbm_percentiles.append(lgbm_rank / (len(candidate_items) - 1))

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remaining = (n - (i + 1)) / max(rate, 1e-6)
            print(f"      ... {i+1:,}/{n:,} (%{100*(i+1)/n:.1f}) | "
                  f"elapsed: {elapsed/60:.1f} min | estimated remaining: {remaining/60:.1f} min", flush=True)

    in_pool_arr = np.array(in_pool_flags)
    via_collab_arr = np.array(via_collab_flags)
    via_content_arr = np.array(via_content_flags)

    print(f"  [{label}] RESULT ({n:,} rows):")
    print(f"    entered the candidate pool         : %{100*in_pool_arr.mean():.2f}")
    print(f"      -- via collab (Item-KNN)          : %{100*via_collab_arr.mean():.2f}")
    print(f"      -- via content (BM25)             : %{100*via_content_arr.mean():.2f}")
    result = {
        "n": n,
        "in_pool_rate": float(in_pool_arr.mean()),
        "via_collab_rate": float(via_collab_arr.mean()),
        "via_content_rate": float(via_content_arr.mean()),
        "lgbm_percentile_mean": None,
        "lgbm_top10pct_rate": None,
    }
    if lgbm_percentiles:
        pct_arr = np.array(lgbm_percentiles)
        top10 = float((pct_arr <= 0.10).mean())
        print(f"    LightGBM rank percentile for those that entered the pool (0=best, 1=worst):")
        print(f"      mean: {pct_arr.mean():.3f} | median: {np.median(pct_arr):.3f} | "
              f"share staying in the top 10%%: %{100*top10:.2f}")
        result["lgbm_percentile_mean"] = float(pct_arr.mean())
        result["lgbm_top10pct_rate"] = top10
    else:
        print("    No rows entered the pool at all, LightGBM rank statistics could not be computed.")
    return result


def main():
    args = parse_args()
    weights = {"click": args.click_weight, "purchase": args.purchase_weight}

    print("[1/5] Loading data...")
    events_df = load_user_event_data(os.path.join(args.data_path, args.events_file))
    items_df = load_item_data(os.path.join(args.data_path, args.items_file))
    print(f"      total interactions: {len(events_df):,}")

    print("[2/5] Splitting...")
    train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    print(f"      train: {len(train_df):,} | test: {len(test_df):,}")

    if args.fit_user_sample_frac < 1.0:
        sampled_users = train_df["client_id"].drop_duplicates().sample(
            frac=args.fit_user_sample_frac, random_state=42
        )
        train_df_for_fit = train_df[train_df["client_id"].isin(sampled_users)]
        print(f"      %{args.fit_user_sample_frac*100:.0f} user sample for fit(): "
              f"{len(train_df_for_fit):,} rows")
    else:
        train_df_for_fit = train_df

    print("[3/5] Training Two-Stage Reranker...")
    model_cls = MODEL_REGISTRY["two_stage_reranker"]
    model = model_cls(
        weights=weights, n_neighbors=args.n_neighbors, n_candidates=args.n_candidates,
        inner_test_ratio=args.inner_test_ratio, num_boost_round=args.num_boost_round,
    )
    run_with_heartbeat(lambda: model.fit(train_df_for_fit, items_df=items_df), label="fit()")

    # Cold/warm item definition: based on train_df, the data the SERVE
    # model is actually trained on (even if fit_user_sample_frac<1, the
    # serve models are retrained inside fit() on the FULL train_df --
    # see two_stage_reranker.py).
    item_train_counts = train_df.groupby("item_id").size()
    is_cold_item = test_df["item_id"].map(lambda iid: item_train_counts.get(iid, 0) < args.item_cold_threshold)

    cold_test_df = test_df[is_cold_item].reset_index(drop=True)
    warm_test_df = test_df[~is_cold_item].reset_index(drop=True)
    print(f"[4/5] test set: {len(cold_test_df):,} cold rows (%{100*len(cold_test_df)/len(test_df):.2f}), "
          f"{len(warm_test_df):,} warm rows")

    if args.max_cold_rows is not None and len(cold_test_df) > args.max_cold_rows:
        cold_test_df = cold_test_df.sample(n=args.max_cold_rows, random_state=42).reset_index(drop=True)
        print(f"      sampling cold rows down to {args.max_cold_rows} for speed")

    # A similarly-sized random sample for the warm comparison too (fair comparison + speed)
    n_warm_sample = min(len(warm_test_df), max(len(cold_test_df), 2000))
    warm_sample_df = warm_test_df.sample(n=n_warm_sample, random_state=42).reset_index(drop=True)

    cold_result = _diagnose(cold_test_df, model, "COLD")
    warm_result = _diagnose(warm_sample_df, model, "WARM (comparison sample)")

    print("\n" + "=" * 78)
    print("[5/5] SUMMARY -- Possibility 1 (candidate generation) vs Possibility 2 (reranking)")
    print("=" * 78)
    header = f"{'':<12}{'PoolEntry%':>15}{'ViaCollab%':>13}{'ViaContent%':>14}{'LGBM_RankPct':>14}{'Top10%Rate':>14}"
    print(header)
    for label, res in [("COLD", cold_result), ("WARM", warm_result)]:
        pct_str = f"{res['lgbm_percentile_mean']:.3f}" if res["lgbm_percentile_mean"] is not None else "n/a"
        top10_str = f"%{100*res['lgbm_top10pct_rate']:.1f}" if res["lgbm_top10pct_rate"] is not None else "n/a"
        print(f"{label:<12}{100*res['in_pool_rate']:>14.2f}%{100*res['via_collab_rate']:>12.2f}%"
              f"{100*res['via_content_rate']:>13.2f}%{pct_str:>14}{top10_str:>14}")

    print("\nINTERPRETATION GUIDE:")
    print("  - If 'PoolEntry%' is low for COLD (~close to 0) -> POSSIBILITY 1: the problem is in")
    print("    candidate generation, LightGBM never even gets a chance. If 'ViaContent%' is also")
    print("    low, BM25 isn't catching the cold item either (it may be falling back to")
    print("    PopularityRecommender in content_common.py -- check whether profile_vector is None).")
    print("  - If 'PoolEntry%' for COLD is close to WARM's BUT 'LGBM_RankPct' is notably higher")
    print("    for COLD than WARM (close to 1 = pushed to the bottom of the pool, 'Top10%Rate' low)")
    print("    -> POSSIBILITY 2: LightGBM does see the cold item in the pool but pushes it to the")
    print("    bottom due to the dominance of the item_popularity feature (check feature_importance_).")
    print("  - Both may turn out partially true -- the real goal is to separate out each one's share.")


if __name__ == "__main__":
    main()
