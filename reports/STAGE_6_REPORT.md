# Stage 6 report (lite profile)

The outcome cache: for every question of the cached splits, the full decision tree (K in {3, 5}, depth 3, 15 nodes), a tentative answer and sub-query by the helper (Qwen/Qwen2.5-1.5B-Instruct) at every node, and an answer by every tier (S = Qwen/Qwen2.5-0.5B-Instruct, M = Qwen/Qwen2.5-3B-Instruct, L = Qwen/Qwen2.5-7B-Instruct) at every node. Greedy decoding, prompts v1, E5 top-10 per search.

## Completeness

| Split | Questions | Rows | Rows per question |
|---|---|---|---|
| val | 500 | 22,500 | 45 |
| train_pool | 5,000 | 225,000 | 45 |
| test_nq | 500 | 22,500 | 45 |
| test_hotpotqa | 500 | 22,500 | 45 |
| test_triviaqa | 500 | 22,500 | 45 |
| test_popqa | 500 | 22,500 | 45 |
| test_2wikimultihopqa | 500 | 22,500 | 45 |
| test_musique | 500 | 22,500 | 45 |
| test_bamboogle | 125 | 5,625 | 45 |

Every question has 45 tier rows (15 nodes x 3 tiers): **yes** (8,625 of 8,625).

## Runs

| Source | Calls | GPU-hours |
|---|---|---|
| stage4_r1 | 4,000 | 0.1 |
| stage4_r2 | 4,848 | 0.3 |
| stage4_r3 | 33,296 | 2.4 |
| stage6_r1 | 109,166 | 4.4 |
| stage6_r2 | 151,585 | 15.6 |
| stage6_r3 | 139,436 | 20.9 |

Workstation E5 retrieval between rounds: round 2: 17,250 sub-queries, 10,103 new, 42 min; round 3: 34,500 sub-queries, 8,499 new, 37 min.

## Answer F1 by depth (%)

Mean over all nodes of a depth; "Best node" = mean over questions of the best F1 among the 15 nodes (an upper bound for that tier).

**Validation**

| Tier | Depth 0 | Depth 1 | Depth 2 | Depth 3 | Best node |
|---|---|---|---|---|---|
| S | 10.0 | 36.0 | 31.8 | 30.6 | 50.5 |
| M | 23.0 | 47.6 | 49.4 | 49.9 | 63.4 |
| L | 28.7 | 51.2 | 53.4 | 55.8 | 66.8 |

**Training pool**

| Tier | Depth 0 | Depth 1 | Depth 2 | Depth 3 | Best node |
|---|---|---|---|---|---|
| S | 8.4 | 32.9 | 31.4 | 29.4 | 49.6 |
| M | 21.9 | 46.3 | 48.8 | 49.4 | 64.9 |
| L | 28.4 | 51.5 | 53.4 | 54.3 | 67.6 |

**Test (all sets)**

| Tier | Depth 0 | Depth 1 | Depth 2 | Depth 3 | Best node |
|---|---|---|---|---|---|
| S | 11.9 | 28.4 | 28.0 | 27.2 | 44.3 |
| M | 21.8 | 37.7 | 39.5 | 40.2 | 55.9 |
| L | 27.2 | 41.9 | 44.5 | 45.1 | 59.4 |

Test sets, top-3 single step (node 3) / best node, F1 %:

| Dataset | S node 3 | S best | M node 3 | M best | L node 3 | L best |
|---|---|---|---|---|---|---|
| 2wikimultihopqa | 22.9 | 42.4 | 28.0 | 53.6 | 32.6 | 58.2 |
| bamboogle | 10.9 | 26.4 | 21.4 | 39.8 | 32.5 | 50.9 |
| hotpotqa | 22.4 | 39.0 | 34.1 | 54.4 | 36.6 | 57.8 |
| musique | 6.5 | 17.6 | 10.4 | 26.9 | 12.7 | 30.3 |
| nq | 32.7 | 52.4 | 49.0 | 66.0 | 51.0 | 67.7 |
| popqa | 42.6 | 55.3 | 45.0 | 59.9 | 48.7 | 62.6 |
| triviaqa | 46.7 | 63.8 | 63.3 | 78.6 | 66.7 | 82.1 |

Any tier, any node (oracle upper bound, all cached questions): F1 71.0%.

## Sub-queries

51,750 helper sub-queries: 27.4% repeat the question (after normalisation), 0.0% empty (then the question is searched). At depth 2-3, 38.3% of retrievals add fewer than K new passages (the top 10 overlap the evidence).

## Match with the Stage 4 pilot

Mean F1 (%) by tier and depth: the 500 pilot questions (Stage 4) against the rest of the training pool (same split, disjoint questions). Within noise = difference at most 2 standard errors, with the question as the sampling unit (per-question mean F1 at that depth).

| Tier | Depth | Pilot | Rest of training pool | 2 SE | Within noise |
|---|---|---|---|---|---|
| S | 0 | 8.9 | 8.4 | 2.3 | yes |
| S | 1 | 29.6 | 33.3 | 3.7 | yes |
| S | 2 | 29.7 | 31.6 | 3.6 | yes |
| S | 3 | 28.1 | 29.5 | 3.5 | yes |
| M | 0 | 23.6 | 21.7 | 3.7 | yes |
| M | 1 | 43.6 | 46.6 | 4.1 | yes |
| M | 2 | 45.1 | 49.2 | 4.1 | no |
| M | 3 | 45.7 | 49.8 | 4.1 | yes |
| L | 0 | 29.0 | 28.3 | 3.9 | yes |
| L | 1 | 48.2 | 51.8 | 4.2 | yes |
| L | 2 | 50.3 | 53.7 | 4.2 | yes |
| L | 3 | 51.3 | 54.7 | 4.2 | yes |

11 of 12 within noise (rule: all but at most one, as 2 SE is a ~95% band) -> **match**. The cells share the same 500 questions, so they are not independent tests: a pilot sample that is slightly harder shows up in every depth >= 1 cell at once.

Row-level reproduction: 22,500 pilot answer rows (tiers S, M, L) are also in the cache; 22,489 have the same F1 and 11 differ (the cache regenerated a few calls whose prompt keys did not match Stage 4's; greedy vLLM output can change with batch composition).

## Action-mask cost estimates

95th percentile of each action's cost by step depth over the training pool (primary prices, in c_ref = 45.68 micro-USD). Every view is in `reports/stage6/mask_costs.json`.

| Action | Depth 0 | Depth 1 | Depth 2 | Depth 3 |
|---|---|---|---|---|
| RETRIEVE(3) | 0.84 | 1.35 | 1.65 | - |
| RETRIEVE(5) | 0.91 | 1.42 | 1.68 | - |
| ANSWER(L) | 0.40 | 1.16 | 1.88 | 2.35 |
| ANSWER(M) | 0.11 | 0.44 | 0.75 | 0.95 |
| ANSWER(S) | 0.07 | 0.10 | 0.18 | 0.22 |

## Done when

- Every question in every split has 45 tier rows: **yes**.
- The statistics match the Stage 4 pilot within noise: **yes**.

Stage 6 is **done**.
