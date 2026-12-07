# Stage 6: Building the outcome cache

**Status: done** (commit d361b9a) · Report: [reports/STAGE_6_REPORT.md](../../reports/STAGE_6_REPORT.md)

## Why this stage is needed

Training a controller with reinforcement learning needs millions of episodes. Calling real language
models millions of times is impossible on 30 GPU-hours a week. But with greedy decoding every call is
deterministic, so each question has a finite set of possible paths (15 evidence nodes x 3 answering tiers).
Running every path **once** and storing the outcome turns training into table lookups. This cache is the
core idea that makes the whole project feasible.

## Purpose

For every question in every split, build the full decision tree with the real models and store, per
(question, node, tier): the passages, sub-queries, tentative answer and its log-probability, the tier's
answer, EM/F1, token counts and costs. Then compute the 95th-percentile cost estimates the action mask uses.

The tree per question: depth 0 (no retrieval), depth 1 (K = 3 or 5), depth 2 (4 nodes), depth 3 (8 nodes) = 15 nodes;
6 sub-queries and 15 tentative answers by the helper model, 45 tier answers.

## What was expected (done-when)

Every question in every split has 45 tier rows, and the cache statistics match the Stage 4 pilot within noise.

## What was done and the outcome

- **388,125 rows** (8,625 questions x 15 nodes x 3 tiers), built in three Kaggle rounds (4.4, 15.6 and 20.9 GPU-hours = 40.9, plus 2.8 reused from Stage 4).
- Best-node F1 on validation: S 50.5, M 63.4, L 66.8; best over any tier at any node 71.0. So a perfect controller has a lot of room above any single fixed strategy.
- Pilot match: 11 of 12 (tier x depth) cells within 2 standard errors; 22,489 of 22,500 pilot rows reproduced exactly.
- The 95th-percentile mask costs per action and depth are computed from the training pool.

## Departures from the plan

- **Pilot-match test**: the first check used a row-level standard error, which ignores that a question's nodes are correlated, and failed (5 of 12). With the question as the sampling unit it passes 11 of 12. The pilot questions score about 3.5 F1 lower at depth >= 1, a sample effect, not a cache error.
- **Build time**: depth-3 prompts carry more passages, so 3B/7B calls took about 50% longer than projected; round 3 used 11.6 h of a 12 h session. Rounds this size should be split in two.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/cache/build.py` | Level-by-level tree building with a generation store that reuses finished calls |
| `scripts/s06_cache.py` | Workstation side: write each round's jobs, ingest outputs, run searches |
| `scripts/s06_build.py` | Assemble the final cache rows with F1, tokens and costs |
| `scripts/publish_jobs.sh` | Publish job files to the `stage6-jobs` branch for Kaggle |
| `kaggle/run_round.sh`, `kaggle/run_stage6.sh` | Run one round of jobs on Kaggle's two T4s |
| `tests/test_cache.py` | 15 nodes, no duplicate passages, depth-1 slices |

## Feeds into

Stage 7's simulator replays this cache; Stage 8 computes features on it; Stages 10–13 train and evaluate on it. Stages 12 and 13 reuse this round-based machinery for their own Kaggle runs.
