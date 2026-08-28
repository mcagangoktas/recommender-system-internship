"""Train and evaluate recommender system models on user event data.

This is the entry point of the recommendation system project. It loads
user interaction (event) data and optional item metadata, splits it into
train/test sets according to the selected strategy, fits the selected
model (see `MODEL_REGISTRY`), evaluates it at top-K, and appends the run
results to a CSV experiment log.

Example:
    python main.py --model als --data-path data/ --k 10
    python main.py --model item_knn --data-path data/ --split-mode leave_last_out
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import time
from datetime import datetime

from src.util.data_loading import load_user_event_data, load_item_data
from src.util.evaluation import per_user_temporal_split, global_temporal_split, leave_last_item_out_split, global_split_no_item_leakage, leave_last_n_events_out_split, evaluate_model
from src.util.experiment_log import log_experiment
from src.models.popularity import PopularityRecommender
from src.models.item_based_knn import ItemBasedKNNRecommender
from src.models.user_based_knn import UserBasedKNNRecommender
from src.models.matrix_factorization import MatrixFactorizationRecommender
from src.models.als import ALSRecommender
from src.models.bm25_content import BM25ContentRecommender
from src.models.embedding_content import SBERTContentRecommender, LLMEmbeddingContentRecommender
from src.models.hybrid_cold_start import HybridColdStartRecommender
from src.models.embedding_hybrid import EmbeddingHybridRecommender
from src.models.two_tower import TwoTowerRecommender
from src.models.two_stage_reranker import TwoStageReranker


MODEL_REGISTRY = {
    'popularity': PopularityRecommender,
    'item_knn': ItemBasedKNNRecommender,
    'user_knn': UserBasedKNNRecommender,
    'matrix_factorization': MatrixFactorizationRecommender,
    'als': ALSRecommender,
    'bm25_content': BM25ContentRecommender,
    'sbert_content': SBERTContentRecommender,
    'llm_embedding_content': LLMEmbeddingContentRecommender,
    'hybrid_cold_start': HybridColdStartRecommender,
    "embedding_hybrid": EmbeddingHybridRecommender,
    "two_tower": TwoTowerRecommender,
    "two_stage_reranker": TwoStageReranker,
}

def parse_args():
    """Define and parse command-line arguments.

    All supported models and their model-specific hyperparameters (e.g.
    ALS, embedding_hybrid, two_tower, two_stage_reranker) are declared
    here. Arguments that don't apply to the selected model are simply
    ignored in `main()`.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Recommender system training + evaluation")
    parser.add_argument('--model', required=True, choices=MODEL_REGISTRY.keys())
    parser.add_argument('--data-path', required=True, help='Folder containing the data files')
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--items-file', default='item_information_clean.csv')
    parser.add_argument('--k', type=int, default=10, help='Top-K used for evaluation')
    parser.add_argument('--test-ratio', type=float, default=0.2)
    parser.add_argument('--min-interactions', type=int, default=3)
    parser.add_argument('--split-mode', choices=['per_user', 'global', 'leave_last_out', 'global_no_leak', 'leave_last_n'], default='global')
    parser.add_argument('--click-weight', type=float, default=1.0)
    parser.add_argument('--purchase-weight', type=float, default=3.0)
    parser.add_argument('--n-factors', type=int, default=50,
                        help='Latent factor dimension for Matrix Factorization (SVD). Ignored by other models.')
    parser.add_argument('--als-iterations', type=int, default=10,
                        help='Number of iterations for ALS. Only applies when --model als.')
    parser.add_argument('--als-regularization', type=int, default=0.1,
                        help='Ridge regularization coefficient for ALS. Only applies when --model als.')
    parser.add_argument('--als-alpha', type=float, default=40.0,
                        help='Confidence scaling coefficient for ALS. Only applies when --model als.')
    parser.add_argument('--n-neighbors', type=int, default=120, help='Number of neighbors for Item/User-Based KNN.')
    parser.add_argument('--no-exclude-seen', action='store_true')
    parser.add_argument('--item-sample-size', type=int, default=None)
    parser.add_argument("--emb-hybrid-dim", type=int, default=64, help="embedding_hybrid: embedding dimension.")
    parser.add_argument("--emb-hybrid-hash-buckets", type=int, default=512, help="embedding_hybrid: number of content feature hashing buckets.")
    parser.add_argument("--emb-hybrid-epochs", type=int, default=10, help="embedding_hybrid: number of training epochs.")
    parser.add_argument("--emb-hybrid-batch-size", type=int, default=4096, help="embedding_hybrid: batch size.")
    parser.add_argument("--emb-hybrid-lr", type=float, default=0.01, help="embedding_hybrid: learning rate.")
    parser.add_argument("--emb-hybrid-negative-sampling", choices=["uniform", "popularity"], default="popularity")
    parser.add_argument("--emb-hybrid-popularity-alpha", type=float, default=0.75)
    parser.add_argument("--use-faiss", action="store_true")
    parser.add_argument("--faiss-index-path", default="data/item_index.faiss")
    parser.add_argument("--faiss-reduce-dim", type=int, default=128)
    parser.add_argument("--two-tower-id-dim", type=int, default=32)
    parser.add_argument("--two-tower-hidden-dim", type=int, default=64)
    parser.add_argument("--two-tower-output-dim", type=int, default=32)
    parser.add_argument("--two-tower-epochs", type=int, default=15)
    parser.add_argument("--two-tower-batch-size", type=int, default=4096)
    parser.add_argument("--two-tower-lr", type=float, default=0.01)
    parser.add_argument("--reranker-n-candidates", type=int, default=50, help="two_stage_reranker: number of candidates to request from each sub-model.")
    parser.add_argument("--reranker-inner-test-ratio", type=float, default=0.2, help="two_stage_reranker: fraction of train_df held out for reranker labels (inner split).")
    parser.add_argument("--reranker-num-boost-round", type=int, default=100, help="two_stage_reranker: number of LightGBM boosting rounds.")
    parser.add_argument('--content-use-all-events', action='store_true')
    parser.add_argument('--hybrid-strategy', choices=['weighted', 'rrf'], default='weighted')
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--n-candidates-multiplier', type=int, default=3)
    parser.add_argument('--n-click-holdout', type=int, default=1, help="Used in leave_last_n mode")
    parser.add_argument('--n-purchase-holdout', type=int, default=1, help="Used in leave_last_n mode")
    parser.add_argument('--save-model', default=None, help="If provided, the trained model is saved to this path via joblib.")
    parser.add_argument('--log-path', default='results/experiment_log.csv', help='CSV file that each run\'s results are appended to')
    return parser.parse_args()


def main():
    """Run an end-to-end recommender system experiment.

    Flow: load data -> train/test split -> fit model -> evaluate ->
    log results to results/experiment_log.csv.

    CLI arguments are collected via `parse_args()`; see `MODEL_REGISTRY`
    and the `--help` output for supported models and their parameters.

    Example:
        python main.py --model als --data-path data/ --k 10

    Raises:
        FileNotFoundError: If the events file is not found under `--data-path`.
    """
    args = parse_args()
    weights = {'click': args.click_weight, 'purchase': args.purchase_weight}

    user_event_path = os.path.join(args.data_path, args.events_file)
    print(f'[main] Loading data: {user_event_path}')
    events_df = load_user_event_data(user_event_path)

    items_path = os.path.join(args.data_path, args.items_file)
    items_df = None
    if os.path.isfile(items_path):
        print(f"[main] Loading item data: {items_path}")
        items_df = load_item_data(items_path)

        if args.item_sample_size is not None:
            if args.model not in ('bm25_content', 'sbert_content', 'llm_embedding_content'):
                print(f"[main] WARNING: --item-sample-size only makes sense for content-based models, ignored for '{args.model}'.")
            else:
                original_count = len(items_df)
                items_df = items_df.sample(n=min(args.item_sample_size, original_count), random_state=42).reset_index(drop=True)
                print("Fast test mode")
    else:
        print(f"[main] Item data file not found ({items_path}), "
              f"content-based models will not work.")

    print(f'[main] Splitting data (mode={args.split_mode}, test_ratio={args.test_ratio})')
    if args.split_mode == 'global':
        train_df, test_df = global_temporal_split(events_df, test_ratio=args.test_ratio)
    elif args.split_mode == 'leave_last_out':
        train_df, test_df = leave_last_item_out_split(events_df)
    elif args.split_mode == 'global_no_leak':
        train_df, test_df = global_split_no_item_leakage(events_df, test_ratio=args.test_ratio)
    elif args.split_mode == 'leave_last_n':
        train_df, test_df = leave_last_n_events_out_split(events_df, n_per_event_type={'click': args.n_click_holdout, 'purchase': args.n_purchase_holdout})
    else:
        train_df, test_df = per_user_temporal_split(
            events_df, test_ratio=args.test_ratio, min_interactions=args.min_interactions
        )
    print(f'[main] Train: {len(train_df)} rows | Test: {len(test_df)} rows')

    model_cls = MODEL_REGISTRY[args.model]
    if args.model == 'matrix_factorization':
        model = model_cls(weights=weights, n_factors=args.n_factors)
    elif args.model == 'als':
        model = model_cls(
            weights=weights,
            n_factors=args.n_factors,
            n_iterations=args.als_iterations,
            regularization=args.als_regularization,
            alpha=args.als_alpha,
        )
    elif args.model == 'item_knn':
        model = model_cls(weights=weights, n_neighbors=args.n_neighbors, exclude_seen=not args.no_exclude_seen)
    elif args.model == 'hybrid_cold_start':
        model = model_cls(weights=weights, n_neighbors=args.n_neighbors, exclude_seen=not args.no_exclude_seen, strategy=args.hybrid_strategy,
                          alpha=args.alpha, rrf_k=args.rrf_k, n_candidates_multiplier=args.n_candidates_multiplier)
    elif args.model == "embedding_hybrid":
        model = model_cls(
            weights=weights, embedding_dim=args.emb_hybrid_dim,
            n_hash_buckets=args.emb_hybrid_hash_buckets, epochs=args.emb_hybrid_epochs,
            batch_size=args.emb_hybrid_batch_size, learning_rate=args.emb_hybrid_lr,
            negative_sampling=args.emb_hybrid_negative_sampling,
            popularity_alpha=args.emb_hybrid_popularity_alpha,
        )
    elif args.model == "two_tower":
        model = model_cls(
            weights=weights, id_dim=args.two_tower_id_dim, hidden_dim=args.two_tower_hidden_dim,
            output_dim=args.two_tower_output_dim, epochs=args.two_tower_epochs,
            batch_size=args.two_tower_batch_size, learning_rate=args.two_tower_lr,
        )
    elif args.model == "two_stage_reranker":
        model = model_cls(
            weights=weights, n_neighbors=args.n_neighbors,
            n_candidates=args.reranker_n_candidates,
            inner_test_ratio=args.reranker_inner_test_ratio,
            num_boost_round=args.reranker_num_boost_round,
        )
    elif args.model == 'user_knn':
        model = model_cls(weights=weights, n_neighbors=args.n_neighbors)
    elif args.model in ("bm25_content", "sbert_content", "llm_embedding_content"):
        model = model_cls(
                    weights=weights, n_neighbors=args.n_neighbors,
                    use_purchase_only_with_click_boost=not args.content_use_all_events,
                    use_faiss=args.use_faiss, faiss_index_path=args.faiss_index_path,
                    faiss_reduce_dim=args.faiss_reduce_dim,
        )
    else:
        model = model_cls(weights=weights)

    print(f'[main] Training model: {args.model}')
    fit_start = time.time()
    model.fit(train_df, items_df=items_df)
    fit_seconds = time.time() - fit_start

    if args.save_model:
        model.save(args.save_model)
        print(f'[main] Model saved: {args.save_model}')

    print(f'[main] Running evaluation (k={args.k})')
    eval_start = time.time()

    test_user_ids = test_df['client_id'].unique().tolist()
    model.warm_cache(test_user_ids)

    scores = evaluate_model(
        recommend_fn=lambda user_id: model.recommend(user_id, k=args.k),
        test_df=test_df,
        k=args.k
    )
    eval_seconds = time.time() - eval_start

    print('\n--- RESULTS ---')
    print(f'Model: {args.model} | weights: {weights} | k={args.k}')
    for metric, value in scores.items():
        print(f"  {metric}: {value:.4f}")
    print('\n--- TIMING ---')
    print(f' Fit: {fit_seconds:.2f}')
    print(f' Evaluate: {eval_seconds:.2f}')
    print(f' Total: {fit_seconds + eval_seconds:.2f}')

    log_row = {
        'run_timestamp': datetime.now().isoformat(timespec='seconds'),
        'model': args.model,
        'click_weight': args.click_weight,
        'purchase_weight': args.purchase_weight,
        'n_factors': args.n_factors if args.model in ('matrix_factorization', 'als') else 'n/a',
        'als_iterations': args.als_iterations if args.model == 'als' else 'n/a',
        'als_regularization': args.als_regularization if args.model == 'als' else 'n/a',
        'als_alpha': args.als_alpha if args.model == 'als' else 'n/a',
        'n_neighbors': args.n_neighbors if args.model in ('item_knn', 'user_knn') else 'n/a',
        'exclude_seen': (not args.no_exclude_seen) if args.model == 'item_knn' else 'n/a',
        'k': args.k,
        'split_mode': args.split_mode,
        'test_ratio': args.test_ratio,
        'min_interactions': args.min_interactions if args.split_mode == 'per_user' else 'n/a',
        'train_rows': len(train_df),
        'test_rows': len(test_df),
        **{metric: round(value, 4) for metric, value in scores.items()},
        'fit_time_sec': round(fit_seconds, 2),
        'evaluate_time_sec': round(eval_seconds, 2),
        'total_time_sec': round(fit_seconds + eval_seconds, 2),
    }
    log_experiment(args.log_path, log_row)
    print(f'\n[main] Results appended to {args.log_path}.\n')

if __name__ == "__main__":
    main()
