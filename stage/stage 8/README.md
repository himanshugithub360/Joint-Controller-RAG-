# Stage 8: Features and the complexity classifier

**Status: done** (commit f238736) · Report: [reports/STAGE_8_REPORT.md](../../reports/STAGE_8_REPORT.md)

## Why this stage is needed

The controller can only make good choices from what it can observe. It needs to know how hard the
question looks, how good the evidence so far is, how confident the cheap model already is, how far it has
gone, and how much budget is left. These signals must be computed **identically** in the simulator and in
live runs, or a policy trained on the cache would see different inputs in deployment.

## Purpose

An 84-dimensional observation per tree node:

| Group | Dims | Content |
|---|---|---|
| Query | 64 | PCA of the question's E5 embedding (fitted on the training pool) |
| Complexity | 4 | Adaptive-RAG classifier probabilities (no / single / multi-step retrieval), question length |
| Evidence | 6 | top-1 score, mean top-K score, their difference, overlap with the previous step, new passages, total passages |
| Confidence | 3 | tentative answer's mean log-prob, whether it changed, whether it appears in the evidence |
| Progress | 5 | one-hot depth, input tokens so far |
| Budget | 2 | remaining budget share, log(B_0 / c_ref), added at run time |

The 82 budget-free features are precomputed for every cache node; the Adaptive-RAG classifier is retrained with its own code and released labels.

## What was expected (done-when)

Features computed from the cache equal features computed live (for 100 nodes), dimension 84, no NaN.

## What was done and the outcome

- Adaptive-RAG's classifier retrained with its own script reaches **53.70%** validation accuracy (best of 15/25/35 epochs: 25).
- 82 budget-free features stored for all 129,375 cache nodes; the simulator's observation is 84-dimensional.
- Cache = live: equal on all 2,702 gate nodes whose live inputs match the cache (100 of 100 sampled). Log-probs are compared within 0.01 because GPU noise moves them slightly (median 1e-4).

## Departures from the plan

- **Classifier training**: t5-large at batch 32 does not fit a 15 GB T4, so batch 32 is reached as 8 x 4 gradient accumulation; epochs {15, 25, 35} instead of five values (GPU quota).
- **Label set**: the FLAN-T5-XL labels (of Adaptive-RAG's three released sets), the closest to the lite tiers.
- **Feature details** the plan left open (exactly which passages the evidence scores use, how overlap and input tokens are counted) are fixed in `features/build.py`.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/features/build.py` | The 82 budget-free features of a node |
| `src/budgetrag/features/classifier.py` | Adaptive-RAG classifier at inference time |
| `scripts/s08_features.py` | PCA, features for every node, cache = live check |
| `kaggle/run_stage8.sh`, `kaggle/stage8_classify.py` | Train the classifier and score our questions on Kaggle |
| `envs/adaptive-rag-classifier.txt` | Classifier training environment |
| `tests/test_features.py` | 84 dims, no NaN, cache = live |

## Feeds into

Stage 9's network reads these 84 features; the classifier's output is also baseline B4 in Stage 13.
