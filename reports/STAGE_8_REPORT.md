# Stage 8 report: features and the complexity classifier

## Complexity classifier (Adaptive-RAG)

- Adaptive-RAG's own training script (`classifier/run_classifier.py`, commit 0c88670) and its released labels: `flan_t5_xl/binary_silver/train.json` (3,692 questions; labels from its FLAN-T5-XL runs plus dataset-bias labels), validated on `silver/valid.json` (1,350). t5-large, lr 3e-5, batch 32 (as 8 x 4 gradient accumulation on a T4), seed 42. Not relabelled. One Kaggle session (two T4s, one run per GPU at a time): 2.3 h including scoring the project's questions.
- Epoch sweep (validation accuracy, %): 15 epochs 51.78, 25 epochs 53.70, 35 epochs 53.63
- Kept: **25 epochs, validation accuracy 53.70%**; our scoring of the same checkpoint (`kaggle/stage8_classify.py`, used for every project question) gives 53.70%.
- The run-time scorer (`budgetrag.features.classifier`, current transformers, CPU) on the downloaded checkpoint reproduces the Kaggle probabilities of 40 random questions to 1.2e-05 (same class for 100%).
- Checkpoint: `data/stage8/stage8_classifier/model/` (2.95 GB, not in git).

Mean class probabilities per dataset (A no retrieval, B single-step, C multi-step) and the share of each predicted class:

| Dataset | P(A) | P(B) | P(C) | Predicted A / B / C |
|---|---|---|---|---|
| 2wikimultihopqa | 0.24 | 0.13 | 0.63 | 30% / 6% / 64% |
| bamboogle | 0.07 | 0.36 | 0.57 | 2% / 41% / 58% |
| hotpotqa | 0.10 | 0.26 | 0.63 | 7% / 25% / 69% |
| musique | 0.02 | 0.20 | 0.77 | 0% / 17% / 83% |
| nq | 0.09 | 0.88 | 0.02 | 0% / 99% / 0% |
| popqa | 0.07 | 0.52 | 0.41 | 1% / 58% / 41% |
| triviaqa | 0.19 | 0.70 | 0.10 | 11% / 84% / 5% |

MuSiQue by hop count: 2 hops P(C) 0.73; 3 hops P(C) 0.82; 4 hops P(C) 0.87

## Query embedding

E5-base-v2 (`query: ` prefix) for all 9,125 questions; PCA to 64 dimensions fitted on the 5,000 train-pool questions keeps 48.6% of the variance (first component 5.1%).

## Features

129,375 cache nodes (8,625 questions x 15) x 82 budget-free features, stored raw as the cache column `features` (every tier row of a node carries it); the environment adds B_t / B_0 and log(B_0 / c_ref). `load_split(..., features=True)` standardises with the train-pool scaler (`data/stage8/scaler.json`; one-hot and 0/1 features unscaled), and the simulator's observation is then 84-dimensional.

| Group | Dims | Feature | Train mean | Train std | Min | Max |
|---|---|---|---|---|---|---|
| query | 64 | PCA components | 0 | 0.033-0.130 | | |
| complexity | 4 | p_no_retrieval | 0.095 | 0.123 | 0.000 | 0.915 |
|  |  | p_single_step | 0.575 | 0.377 | 0.000 | 1.000 |
|  |  | p_multi_step | 0.330 | 0.379 | 0.000 | 1.000 |
|  |  | question_len | 0.251 | 0.169 | 0.078 | 1.797 |
| evidence | 6 | top1_score | 0.744 | 0.270 | 0.000 | 0.949 |
|  |  | mean_topk_score | 0.739 | 0.268 | 0.000 | 0.945 |
|  |  | top1_minus_topk | 0.008 | 0.010 | 0.000 | 0.117 |
|  |  | overlap_prev | 0.666 | 0.402 | 0.000 | 1.000 |
|  |  | new_passages | 0.612 | 0.310 | 0.000 | 1.000 |
|  |  | total_passages | 0.559 | 0.229 | 0.000 | 1.000 |
| confidence | 3 | tent_logprob | -0.173 | 0.130 | -1.379 | -0.001 |
|  |  | tent_changed | 0.432 | 0.495 | 0.000 | 1.000 |
|  |  | tent_in_evidence | 0.592 | 0.492 | 0.000 | 1.000 |
| progress | 5 | depth_0 | 0.067 | 0.249 | 0.000 | 1.000 |
|  |  | depth_1 | 0.133 | 0.340 | 0.000 | 1.000 |
|  |  | depth_2 | 0.267 | 0.442 | 0.000 | 1.000 |
|  |  | depth_3 | 0.533 | 0.499 | 0.000 | 1.000 |
|  |  | input_tokens | 1.013 | 0.574 | 0.021 | 2.495 |
| budget | 2 | B_t / B_0, log(B_0 / c_ref) | run time | | | |

Sanity check (train-pool nodes): AUC of each feature for 'the helper's tentative answer is an exact match' — tent_logprob 0.650, tent_in_evidence 0.734, top1_score 0.558, p_no_retrieval 0.563, p_multi_step 0.490.

## Cache features = live features

The Stage 7 gate replayed 2,724 nodes live (fresh E5 search, every helper call re-run on Kaggle). The live runner's records go through the same `node_features()` as the cache's.
- 2,702 live nodes have the same inputs as the cache (passages, hits, helper answers and token counts; mean log-prob within 0.01). The other 22 differ because a live helper call or search came out differently, the same 1% the gate measured.
- Re-generated mean log-probs differ by GPU noise even when the text is identical: median 1.1e-04, 99th percentile 6.0e-03.
- **2,702 of 2,702** nodes with the same inputs give the cached features (to 2e-6; retrieval memos keep 6 decimals); the 100-node sample: 100 of 100. **Equality test: PASS.**

## Departures

- Classifier batch 32 as 8 x 4 gradient accumulation (15 GB T4; the schedule counts optimiser steps, so the update count is unchanged) and epochs {15, 25, 35} instead of {15, 20, 25, 30, 35} (GPU quota).
- Label set: Adaptive-RAG releases three (FLAN-T5-XL, FLAN-T5-XXL, GPT-3.5); FLAN-T5-XL's is used as the closest to the lite tiers (0.5-7B).
- Evidence features use each step's own retrieval: top-1 / mean / top-1 minus K-th score of the passages the step added; 'overlap' is the share of the step's top-K hits already in the parent's evidence; 'new passages' is the number added / 5. Input tokens so far count the helper prompts on the path (tentative answers and sub-queries), as the plan's 'input tokens so far / 4,096'.
- The cache's `search_query` column is the query a node's children search (Stage 6 overwrites it when a node is expanded); the feature builder takes each node's retrieving query from its parent. The Stage 6 docstring now says so.
