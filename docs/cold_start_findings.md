# Cold-Start Findings -- Reranker and Two-Tower

This document contains the experimental details behind the summary in
`README.md`. The goal is to go beyond "which model is better" and show,
at a mechanistic level, WHERE the cold-start behavior actually comes from.

## 1) Two-Stage Reranker: the bottleneck is candidate generation, not reranking

The reason the reranker scores Hit Rate@10 = 0.0 on item cold-start was
tested by splitting the pipeline into two stages (`diagnose_reranker_candidates.py`):

- Rate at which cold items make it into the candidate pool (Item-KNN ∪ BM25):
  **0.80%** (warm: 6.97%). Entry via Item-KNN is **0%** (structural --
  there is no co-occurrence signal); almost all entries come through BM25.
- Even for the rare cold items that do enter the pool, the LightGBM rank
  percentile is 0.817 (near the bottom of the pool, vs. 0.258 for warm) --
  reranking also suppresses cold items, but this only applies to an
  already tiny subset.

**Ablation evidence (`ablation_reranker_popularity.py`):** the
`item_popularity` feature (by far the #1 feature by importance) was
removed entirely and the model was retrained:

| Model | Cold Hit Rate@10 | Warm Hit Rate@10 |
|---|---|---|
| Full Features | 0.0000 | 0.0282 |
| No Popularity | 0.0000 | 0.0241 (**-14.5%**) |

There is no measurable gain on the cold side, and a disproportionate
cost on the warm side. **Conclusion: fixing this at the reranking stage
is the wrong target.** The actual bottleneck is in the stage-1 candidate
generator models (content/BM25 in particular).

## 2) Cold-start comes from a structural cause, not data quality

The "is the data sparse/low quality" hypothesis was also tested
(`diagnose_data_sparsity.py`):

- Median interactions per item: 68 (not low)
- BM25 nearest-neighbor similarity (a proxy for text diversity): median
  0.351 (listing descriptions are not boilerplate/duplicated)
- Share of items with an exactly identical description: 0.03%

None of these support the data-quality hypothesis. The real number is:
**35.3% of the catalog (19,620 of 55,607 items) falls below the cold
threshold (<5 interactions).** This is the natural and unavoidable
consequence of a platform (kariyer.net) that continuously receives new
listings within a 5-day observation window -- not a fixable bug.

**There is also a notable gap worth flagging:** although 35% of the
catalog is cold, only 0.80% of it makes it into the candidate pool.
BM25 should in theory be popularity-agnostic (it only looks at text);
this gap suggests that building the user profile vector from past
interactions indirectly pulls it toward the warm/popular region --
a promising direction for future work, but not yet tested.

## 3) Two-Tower: in-batch negative sampling substantially improves warm,
   but doesn't touch cold

Three negative-sampling approaches from the literature were evaluated:

- **Hard Negative Mining** -- not applied at this stage, since it
  requires periodic full re-scoring and is costly.
- **Session/impression-based negative sampling** -- found infeasible
  with this data, since the `search_id` column in the dataset was found
  to only group rows that were interacted with, and does not contain
  information about items that were shown but not clicked (true
  impressions).
- **In-batch negative sampling** -- using other users' positive items
  within the same batch as free negatives (with logQ-corrected
  softmax/cross-entropy loss to compensate for popularity bias). Found
  feasible and tested (`compare_two_tower_negative_sampling.py`, the
  `negative_sampling="in_batch"` parameter in `two_tower.py`).

| Metric | Popularity (baseline) | In-batch | Change |
|---|---|---|---|
| Precision@10 | 0.0040 | 0.0205 | 5.1x |
| Recall@10 | 0.0145 | 0.0540 | 3.7x |
| MAP@10 | 0.0051 | 0.0226 | 4.4x |
| NDCG@10 | 0.0094 | 0.0408 | 4.3x |
| Warm Hit Rate | 0.0107 | 0.0559 | 5.2x |
| **Cold Hit Rate** | 0.0008 | **0.0001** | **decreased** |

There is a striking improvement in the aggregate/warm metrics, but the
cold hit rate did not improve -- it got worse. The likely reason: cold
items are already almost never present as positives within a batch, so
they neither benefit from this new loss during training nor from the
logQ correction (which can only be applied to items that actually
appear in the batch).

**This is the second case that aligns with the project's central
thesis:** a technique that dramatically improves aggregate metrics does
not solve the cold-start problem at all -- it even slightly worsens it.
Reporting aggregate metrics alone can be misleading; a cold/warm
breakdown is essential.

## Overall Takeaway

Three separate experiments (reranker ablation, data sparsity test,
two-tower negative sampling) converge on the same conclusion: in this
project, cold-start is not a flaw that can be fixed within a model's
loss function or hyperparameters -- it is a structural constraint at
the level of **candidate generation / never entering the training
signal at all**. Improvement efforts should be directed at these two
areas (candidate generation quality, and strategies for bringing cold
items into training -- e.g. content-only warm-start embeddings,
meta-learning-style few-shot approaches); interventions made at the
reranking/loss level (removing item_popularity, changing the negative
sampling strategy) cost something on the warm side without producing a
meaningful gain on the cold side.
