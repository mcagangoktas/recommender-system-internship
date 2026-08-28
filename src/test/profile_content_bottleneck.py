import argparse, time, os, sys
import numpy as np
import pandas as pd
from scipy import sparse
from src.models.bm25_content import BM25ContentRecommender

sys.path.insert(0, '.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--items-file', default='item_information_clean.csv')
    parser.add_argument('--sample-size', type=int, default=5000)
    parser.add_argument('--click-weight', type=float, default=1.0)
    parser.add_argument('--purchase-weight', type=float, default=3.0)
    parser.add_argument('--n-neighbors', type=int, default=120, help='Number of neighbors for Item/User-Based KNN.')        
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    items_path = os.path.join(args.data_path, args.items_file)

    print(f'[1/5] Loading data: {events_path}, {items_path}')
    t0 = time.time()
    events = pd.read_csv(events_path)
    items = pd.read_csv(items_path)
    print(f"    {time.time() - t0:.1f}s (events={len(events):,} rows, items={len(items):,} rows)")

    print(f'[2/5] Fitting model')
    t0 = time.time()
    weights = {'click': args.click_weight, 'purchase': args.purchase_weight}
    model = BM25ContentRecommender(n_neighbors=args.n_neighbors, weights=weights)
    model.fit(events, items_df=items)
    fit_time = time.time() - t0
    print(f"    {fit_time:.1f}s")

    all_users = list(model.user_history.keys())
    sample_users = all_users[:args.sample_size]
    n_total_users = len(all_users)
    print(f"    a total of {n_total_users:,} users have a profile (made a purchase), testing with {len(sample_users):,} of them")

    print(f'[3/5] STAGE A: building the profile vector for {len(sample_users):,} users (build_profile_vector)...')
    t0 = time.time()
    profile_rows = []
    row_users = []
    for uid in sample_users:
        history = model.user_history[uid]
        pv = model._build_profile_vector(history)
        if pv is not None:
            profile_rows.append(pv)
            row_users.append(uid)
    build_time = time.time() - t0
    per_user_build = build_time / max(len(sample_users), 1)
    print(f"    {build_time:.2f}s total | {per_user_build*1000:.3f}ms per user")
    print(f"     extrapolation for 845000 users: {per_user_build * 845000:.0f}s (~{per_user_build * 845000 / 60:.1f} min)")

    print(f'[4/5] STAGE B: combining {len(profile_rows):,} vectors into a single matrix (vstack)...')
    t0 = time.time()
    if sparse.issparse(profile_rows[0]):
        batch_matrix = sparse.vstack(profile_rows)
    else:
        batch_matrix = np.vstack([r.reshape(1, -1) if r.ndim == 1 else r for r in profile_rows])
    vstack_time = time.time() - t0
    print(f"    {vstack_time:.2f}s (matrix shape: {batch_matrix.shape})")

    query_k = min(args.n_neighbors + 20, model._item_vectors.shape[0])
    print(f'[5/5] STAGE C: single batch kneighbors call (n_neighbors={query_k})...')
    t0 = time.time()
    distances, neighbor_idxs = model._nn_model.kneighbors(batch_matrix, n_neighbors=query_k)
    kneighbors_time = time.time() - t0
    per_user_kneighbors = kneighbors_time / max(len(profile_rows), 1)
    print(f"    {kneighbors_time:.2f}s total | {per_user_kneighbors*1000:.3f}ms per user")
    print(f"    extrapolation for 845000 users (single batch): ~{kneighbors_time * (845000 / len(profile_rows)):.0f}s "
          f"(~{kneighbors_time * (845000 / len(profile_rows)) / 60:.1f} min)")

    print(f"\n[COMPARISON] Old method: a separate kneighbors call per user...")
    t0 = time.time()
    for row in profile_rows[: min(500, len(profile_rows))]:
        model._nn_model.kneighbors(row, n_neighbors=query_k)
    old_method_time = time.time() - t0
    per_user_old = old_method_time / min(500, len(profile_rows))
    print(f"    500 users, one by one: {old_method_time:.2f}s | {per_user_old*1000:.3f}ms per user")
    print(f"    extrapolation for 845000 users (old method): ~{per_user_old * 845000:.0f}s (~{per_user_old * 845000 / 3600:.2f} hours)")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Fit time (once): {fit_time:.1f}s")
    print(f"Profile vector construction (A) - 845K estimate: {per_user_build * 845000:.0f}s")
    print(f"Batch kneighbors (C) - 845K estimate: {kneighbors_time * (845000 / len(profile_rows)):.0f}s")
    print(f"Old (per-user) kneighbors - 845K estimate: {per_user_old * 845000:.0f}s")
    print()
    if per_user_build * 845000 > kneighbors_time * (845000 / len(profile_rows)) * 3:
        print(f"REAL BOTTLENECK: profile vector construction (STAGE A), a plain python loop")
        print(f"The batch kneighbors fix isn't enough on its own, STAGE A also needs to be vectorized")
    else:
        print("REAL BOTTLENECK: kneighbors calls (in the old method). Batching (warm_cache) should largely solve this")

if __name__ == '__main__':
    main()

