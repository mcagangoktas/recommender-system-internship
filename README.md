# Kariyer.net Recommender System -- Recommendation System Internship Project

This repo is a systematically-compared recommender system project built
on 5 days of kariyer.net click/application data (7M+ interactions, 55K+
listings, 820K+ users).

The project is not "I built one model and I'm done" -- it showcases the
**systematic comparison, measurement, and decision-making process**
itself: why each decision was made, why each alternative was rejected,
and which hypotheses were confirmed vs. falsified are documented step
by step.

---

## Main Finding: We Were Looking for Cold-Start on the Wrong Axis

At first glance, the hybrid model provided no benefit at all under a
user-based cold/warm split. Switching axes to look at **item-based**
cold-start instead revealed the real result:

- Item-Based KNN essentially never catches items rarely seen in train,
  Hit Rate@10 = **0.0002** (a structural blind spot: no co-occurrence
  signal).
- The hybrid (weighted) model boosts this by **~30x** (0.0061), at a
  cost of 21-25% on warm items (0.0636 → 0.0501).
- Since 90% of test rows are warm items, this gain disappears entirely
  in the aggregate metric -- without the correct segmentation it would
  never have been noticed at all.

**Lesson:** don't trust the aggregate metric; ask the right question on
the right axis.

---

## Systematic Model Comparison

4 different collaborative filtering models were compared **under
identical conditions** (same split, same metrics, same K):

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 |
|---|---|---|---|---|
| Popularity (baseline) | 0.0028 | 0.0129 | 0.0054 | 0.0086 |
| Matrix Factorization (SVD) | 0.0131 | 0.0299 | 0.0127 | 0.0239 |
| ALS | 0.0133 | 0.0328 | 0.0127 | 0.0246 |
| **Item-Based KNN (final)** | **0.0243** | **0.0586** | **0.0262** | **0.0466** |

Item-Based KNN performed roughly 3x better than the content-based
models (BM25, SBERT) and produced the best result across all metrics.

---

## Methodological Decisions

### Global Temporal Split (Preventing Data Leakage)
Instead of a random train/test split, a **global temporal split** was
used: a single cutoff date, everything before it is train, everything
after is test -- this simulates a real production scenario. It was
compared against a per-user split; the per-user split's train/test
duplication rate (~20-40%) was found to be ~2x higher than the global
split's (~8-21%), leading to the decision to use the global split
(`diagnose_split.py`).

### Bot User Cleanup
**0.567%** of users were generating **11%** of the data. These were
detected and removed using a volume-based rule (click/purchase count
exceeding the 99.5th percentile) combined with a 0.5-second rule
(a physically impossible repeat interval) (`detect_bots.py` →
`clean_data.py`). Skipping this step would mean every model result
below is based on bot-contaminated data.

### Implicit Feedback Weighting
Clicks and purchases were weighted differently; the purchase weight was
optimized via grid search (→ 3). Including clicks (instead of using
purchases only) produced 30-40% better results on every metric -- not
an arbitrary choice, but a measured decision.

### Hyperparameter Optimization
Three parameters of Item-KNN were systematically swept with
`grid_search.py`; diminishing returns were observed at n_neighbors=80,
and that value was chosen.

### Data Quality Checks
Before modeling, duplicate rows, orphan items, sentinel IDs
(item_id=0), and HTML/placeholder contamination in text columns were
detected and cleaned (`clean_data.py`). No finding was removed blindly
-- ratios/distributions were examined first, and decisions were made
afterward.

### Deliberate Exclusion of User-Based KNN
It was found not to scale (`O(n_users^2)`) on a large user base (some
tests didn't finish even after 14+ minutes). Batch optimization was
attempted but wasn't sufficient -- a known problem in the literature,
noted here as a deliberate scoping decision.

### Multilingual (Turkish) Model Selection
Since the data is entirely in Turkish, multilingual models were
deliberately chosen for the content-based embedding models (not the
English-only `all-MiniLM-L6-v2`): `paraphrase-multilingual-MiniLM-L12-v2`
for SBERT, and `BAAI/bge-m3` for the LLM-based model.

### From-Scratch Implementation of BM25 and ALS
Rather than depending on off-the-shelf libraries, the BM25 and ALS
algorithms were implemented from scratch using NumPy/SciPy.

### Common Model Interface
All models implement the `BaseRecommender` abstract class
(`fit`/`recommend`/`save`/`load`). Adding a new model only requires a
new file + a registry entry, without breaking anything that already
exists.

---

## Two-Stage Reranker -- A Critical Trade-off Finding

Looks good in aggregate (NDCG +3.2% over Item-KNN), but **Hit Rate is
exactly 0.0 on item cold-start** -- even worse than Item-KNN's blind
spot (0.0002). This creates a direct tension with the main finding:
"not every aggregate improvement comes for free."

The cause was tested by splitting it into two possibilities (candidate
generation vs. reranking):

- Rate at which cold items enter the candidate pool: **0.80%** (warm:
  6.97%). Entry via Item-KNN is **0%** (structural); almost all entries
  come through BM25.
- Even for the rare cold candidates that do enter the pool, the
  LightGBM rank percentile is 0.817 (near the bottom of the pool, vs.
  0.258 for warm).
- **Ablation evidence:** the `item_popularity` feature (ranked #1 in
  feature importance) was removed and the model retrained -- no
  measurable gain in Cold Hit Rate (0.0000 → 0.0000), and a 14.5% loss
  in Warm Hit Rate.

**Conclusion: the bottleneck is candidate generation, not reranking.**
It was also found that while 35.3% of the catalog falls below the cold
threshold, only 0.80% of it makes it into the candidate pool -- this
gap points to the possibility that the user profile vector on the BM25
side indirectly drifts toward the warm region (not yet tested, future
work).

See [`docs/cold_start_findings.md`](docs/cold_start_findings.md) for
details.

---

## Two-Tower: Negative Sampling Experiment

Instead of the existing popularity-sampled negative sampling, a
logQ-corrected in-batch softmax was tried, using other users' positive
items within the same batch as free negatives
(`negative_sampling="in_batch"`):

| Metric | Popularity (baseline) | In-batch | Change |
|---|---|---|---|
| Precision@10 | 0.0040 | 0.0205 | 5.1x |
| NDCG@10 | 0.0094 | 0.0408 | 4.3x |
| Warm Hit Rate | 0.0107 | 0.0559 | 5.2x |
| **Cold Hit Rate** | 0.0008 | **0.0001** | **decreased** |

There is a striking improvement in the aggregate/warm metrics, but the
cold hit rate got worse -- a third example of the same finding
(aggregate improvement can mask, or even fail to solve, the cold-start
problem). See [`docs/cold_start_findings.md`](docs/cold_start_findings.md)
for details.

---

## Things Tried and Lessons Learned (Honest Negative Results)

- **LightFM** could not be installed (Python 3.12+ incompatibility, the
  library hasn't been updated since 2021) -- confirmed in two different
  environments.
- **Embedding Hybrid** and **Two-Tower** (PyTorch, written from
  scratch) did not beat the Item-KNN baseline. Random/uniform negative
  sampling was shown to cause the model to collapse toward popularity
  (the classic BPR trap); popularity-weighted sampling was tried, but
  produced no meaningful improvement.
- **The user-axis hypothesis was falsified** -- the expectation that
  "the hybrid wins on cold users" did not hold; the hybrid performed
  worse than Item-KNN in every user segment. The right axis turned out
  to be items, not users.

---

## Performance Engineering

- Running a separate kNN query per user for the content-based model
  took ~12 hours for 845K users. This was reduced to ~66 minutes
  (~11x speedup) via batched queries + chunking -- the bottleneck was
  profiled first and optimized second.
- Real vector-DB integration with FAISS: BM25/SBERT vectors (reduced to
  dense form with TruncatedSVD where needed) are written to a FAISS
  index and persisted to disk; the vectorization/encoding step is
  skipped entirely on subsequent runs.

---

## Architectural Diversity

Three different hybrid strategies were compared:
1. Score combination (Weighted / RRF)
2. Embedding-level combination (BPR + PyTorch)
3. Two-stage reranking (candidate generation + LightGBM)

A Two-Tower/Siamese architecture was also tried as a separate approach.

---

## Known Limitations / Methodological Notes

- **Data leakage:** metrics are artificially inflated when
  `exclude_seen=False` is used. This was proven via novel-only analysis
  (`exclude_seen=True`), which is why it is the default behavior.
- **Metric interpretation:** on splits with a single relevant item
  (leave-last-item-out), MAP/NDCG carry no "ranking quality"
  information -- only "found it / didn't find it."
- **Cold-start testing cannot be done on filtered data:** looking for
  "cold items" on a set filtered by a minimum-N-interactions threshold
  can produce meaningless results (the function automatically returns
  0.0) -- this needs to be checked and confirmed, and should not be
  mistaken for an automatic code failure.
- **Scale limitations:** BGE-M3 (LLM embedding) could not complete for
  55K items in a practical amount of time on an M1 Mac, and was
  excluded from scope. The content-based models' user profile vector
  architecture is slow at large scale (845K users) -- it is not
  "production-ready."
- **Negative sampling limitation:** Hard Negative Mining and
  session/impression-based negative sampling exist in the literature,
  but impression data is not available in this project (`search_id`
  only groups rows that were interacted with; there is no information
  about items that were shown but not clicked) -- this method cannot be
  applied with this data.
- **The "re-recommending an already-seen item" debate:** it was found
  that this item genuinely is the "correct answer" for 8-20% of the
  test set (the user re-applies). This was made configurable via the
  `exclude_seen` parameter and deliberately left unresolved -- it is
  both a modeling decision and a product/business decision.
- **Platform note:** on Apple Silicon, running FAISS + PyTorch in the
  same process corrupted the shared BLAS thread pool and caused a
  segfault; resolved with `OMP_NUM_THREADS=1`.

---

## Project Structure

```
main.py                          # CLI entry point, MODEL_REGISTRY
src/models/                      # All recommender models (common BaseRecommender interface)
  base.py                        # Abstract base class
  popularity.py                  # Baseline
  item_based_knn.py               # Final collaborative filtering model
  user_based_knn.py               # Tried, dropped for not scaling
  matrix_factorization.py        # SVD
  als.py                          # From-scratch ALS implementation
  bm25_content.py                 # From-scratch BM25 implementation
  embedding_content.py            # SBERT/BGE-M3-based content model
  content_common.py               # Shared infrastructure for content models
  faiss_content.py                 # FAISS vector-DB integration
  embedding_hybrid.py              # BPR-based embedding hybrid
  hybrid_cold_start.py             # Score-combination (weighted/RRF) hybrid
  two_stage_reranker.py            # Candidate generation + LightGBM reranking
  two_tower.py                     # Two-Tower / Siamese architecture
src/util/
  data_loading.py                  # Data loading, cleaning integration
  evaluation.py                    # Split functions, metrics, cold-start tests
src/test/                         # Diagnostic and experiment scripts (see below)
docs/
  cold_start_findings.md          # In-depth cold-start findings for reranker + two-tower
data/                              # (in .gitignore -- data is not shared)
```

### Notable Diagnostic/Experiment Scripts (`src/test/`)

| Script | Purpose |
|---|---|
| `diagnose_split.py` | Compares leakage rates across split types |
| `detect_bots.py` | Bot user detection |
| `grid_search.py` | Item-KNN hyperparameter sweep |
| `eval_item_coldstart.py` / `eval_cold_warm.py` | Item-based / user-based cold-start evaluation |
| `diagnose_reranker_candidates.py` | Separates candidate generation vs. reranking in the reranker |
| `ablation_reranker_popularity.py` | Ablation test removing the `item_popularity` feature |
| `diagnose_data_sparsity.py` | Measures data sparsity and listing text diversity |
| `compare_two_tower_negative_sampling.py` | Compares Two-Tower popularity vs. in-batch negative sampling |
| `profile_content_bottleneck.py` | Profiles the content model's performance bottleneck |
| `test_volume_vs_density.py` / `test_sparsity_hypothesis.py` | Separates the effect of filtering on volume vs. diversity |

## Setup and Usage

```bash
pip install -r requirements.txt

# Example: train and evaluate Item-Based KNN
python main.py --model item_based_knn --data-path ./data

# Example: run a diagnostic script
python -m src.test.diagnose_data_sparsity --data-path ./data
```

Data is not shared in this repo (the `data/` folder is empty and in
`.gitignore`) -- kariyer.net data is excluded for privacy reasons.
