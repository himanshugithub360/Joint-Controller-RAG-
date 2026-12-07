# Stage 13 report: baselines

## Setup

- Every method gives one row per (validation question, test budget) in the same format as our method (qid, B_0 / c_ref, F1, EM, cost in c_ref, over budget, depth, tier); a method's result row is F1, EM, mean cost and over-budget share at each test budget and the AUC (`budgetrag.baselines.run`).
- Cache baselines (B1-B11) are policies run by the simulator's rollout under the same hard-budget action mask, prices and F1 as the controller. One budget-fallback rule for every rule-based baseline: when the action it wants is masked it answers now, with its intended tier if affordable, else the largest affordable smaller tier. B7's cascade adds its extra tier calls from the same cache arrays (the simulator ends an episode at the first answer).
- Knobs (K, tier, thresholds, router alpha) are chosen separately at each test budget by training-pool F1 (5,000 questions), then run once on validation. B5 and B7 sweep 20 threshold values (B7: 20 x 20 for S and M).
- Fixed node for B6, B7, B10: the B1-B3 strategy with the best training-pool AUC, 1-step K=5 L (path `5`).
- Ours = the Stage 12 final checkpoints (5 seeds). B9 / B10 = our training code (Stage 10 set labels, BC, same settings) with the action mask restricted (`budgetrag.baselines.restrict`), 5 seeds each.

## Validation results

| Id | Method | AUC | F1 @ 0.5 | F1 @ 1 | F1 @ 2 | F1 @ 4 | F1 @ 8 | F1 @ 12 | Cost @ 0.5/1/2/4/8/12 (c_ref) | Max over |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle | Oracle | 0.6428 | 0.340 | 0.557 | 0.686 | 0.723 | 0.748 | 0.748 | 0.14 / 0.34 / 0.54 / 0.72 / 0.88 / 0.88 | 0.000 |
| ours | Ours (Stage 12 final) | 0.4370 ± 0.0022 | 0.280 | 0.271 | 0.497 | 0.511 | 0.539 | 0.537 | 0.26 / 0.36 / 1.30 / 2.79 / 4.19 / 4.53 | 0.016 |
| B1 | B1 (chosen per budget) | 0.2855 | 0.274 | 0.287 | 0.287 | 0.287 | 0.287 | 0.287 | 0.28 / 0.31 / 0.31 / 0.31 / 0.31 / 0.31 | 0.018 |
| B2 | B2 (chosen per budget) | 0.4367 | 0.274 | 0.287 | 0.497 | 0.519 | 0.519 | 0.519 | 0.28 / 0.31 / 1.39 / 1.89 / 1.89 / 1.89 | 0.018 |
| B3 | B3 (chosen per budget) | 0.4293 | 0.274 | 0.287 | 0.497 | 0.446 | 0.554 | 0.554 | 0.28 / 0.31 / 1.39 / 3.25 / 5.76 / 5.76 | 0.018 |
| B4 | B4 Adaptive-RAG classifier depth | 0.4350 | 0.274 | 0.287 | 0.501 | 0.487 | 0.537 | 0.537 | 0.28 / 0.31 / 1.35 / 2.28 / 3.23 / 3.23 | 0.018 |
| B5 | B5 confidence stop | 0.4369 | 0.274 | 0.288 | 0.495 | 0.480 | 0.555 | 0.555 | 0.28 / 0.33 / 1.32 / 1.98 / 5.54 / 5.54 | 0.018 |
| B6 | B6 RouteLLM mf tier router | 0.4343 | 0.274 | 0.287 | 0.486 | 0.519 | 0.519 | 0.519 | 0.28 / 0.31 / 1.43 / 1.89 / 1.89 / 1.89 | 0.018 |
| B7 | B7 FrugalGPT cascade | 0.4288 | 0.230 | 0.289 | 0.481 | 0.519 | 0.519 | 0.519 | 0.18 / 0.39 / 1.35 / 2.30 / 2.30 / 2.30 | 0.004 |
| B8 | B8 classifier depth + RouteLLM tier | 0.4350 | 0.274 | 0.287 | 0.501 | 0.487 | 0.537 | 0.537 | 0.28 / 0.31 / 1.35 / 2.28 / 3.23 / 3.23 | 0.018 |
| B9 | B9 ours, tier fixed to L | 0.4469 ± 0.0019 | 0.287 | 0.292 | 0.497 | 0.519 | 0.548 | 0.556 | 0.31 / 0.36 / 1.30 / 2.13 / 3.68 / 4.62 | 0.048 |
| B9 | B9 ours, tier fixed to M | 0.4079 ± 0.0028 | 0.230 | 0.236 | 0.463 | 0.504 | 0.509 | 0.507 | 0.15 / 0.29 / 1.06 / 2.38 / 2.90 / 3.19 | 0.098 |
| B9 | B9 ours, tier fixed to S | 0.2763 ± 0.0046 | 0.100 | 0.124 | 0.366 | 0.350 | 0.349 | 0.342 | 0.11 / 0.23 / 0.89 / 1.91 / 2.12 / 2.20 | 0.002 |
| B10 | B10 ours, depth fixed to 1 with K = 5 | 0.4343 ± 0.0000 | 0.274 | 0.287 | 0.486 | 0.519 | 0.519 | 0.519 | 0.28 / 0.31 / 1.43 / 1.89 / 1.89 / 1.89 | 0.018 |
| B11 | B11 random at matched cost | 0.3399 ± 0.0034 | 0.202 | 0.192 | 0.434 | 0.335 | 0.456 | 0.462 | 0.18 / 0.31 / 1.14 / 2.79 / 4.19 / 4.42 | 0.006 |
| B12 | B12 Search-R1 7B PPO (as run) | 0.6141 | 0.614 | 0.614 | 0.614 | 0.614 | 0.614 | 0.614 | 9.78 / 9.78 / 9.78 / 9.78 / 9.78 / 9.78 | 1.000 |
| B12 | B12 Search-R1 7B GRPO (as run) | 0.5759 | 0.576 | 0.576 | 0.576 | 0.576 | 0.576 | 0.576 | 8.76 / 8.76 / 8.76 / 8.76 / 8.76 / 8.76 | 1.000 |
| B12 | B12 Search-R1 3B GRPO (as run) | 0.4986 | 0.499 | 0.499 | 0.499 | 0.499 | 0.499 | 0.499 | 1.98 / 1.98 / 1.98 / 1.98 / 1.98 / 1.98 | 1.000 |
| B12 | B12 Search-R1 3B PPO (as run) | 0.4834 | 0.483 | 0.483 | 0.483 | 0.483 | 0.483 | 0.483 | 1.28 / 1.28 / 1.28 / 1.28 / 1.28 / 1.28 | 0.932 |
| B12 | B12 Search-R1 3B PPO (hard budget) | 0.3338 | 0.041 | 0.042 | 0.463 | 0.480 | 0.483 | 0.483 | 1.28 / 1.28 / 1.28 / 1.28 / 1.28 / 1.28 | 0.932 |
| B12 | B12 Search-R1 3B GRPO (hard budget) | 0.3233 | 0.000 | 0.000 | 0.445 | 0.497 | 0.499 | 0.499 | 1.98 / 1.98 / 1.98 / 1.98 / 1.98 / 1.98 | 1.000 |
| B12 | B12 Search-R1 7B PPO (hard budget) | 0.1017 | 0.000 | 0.000 | 0.000 | 0.085 | 0.307 | 0.470 | 9.78 / 9.78 / 9.78 / 9.78 / 9.78 / 9.78 | 1.000 |
| B12 | B12 Search-R1 7B GRPO (hard budget) | 0.0966 | 0.000 | 0.000 | 0.000 | 0.008 | 0.346 | 0.549 | 8.76 / 8.76 / 8.76 / 8.76 / 8.76 / 8.76 | 1.000 |

AUC: area under F1 vs log2(B_0 / c_ref) over the 6 test budgets, divided by the axis width. ± = std over 5 seeds. Max over: the largest share of episodes whose real cost exceeds B_0 (the mask uses 95th-percentile estimates).

All fixed strategies (B1-B3), run in the simulator with the fallback rule:

| Id | Strategy | AUC | F1 @ 0.5 | F1 @ 1 | F1 @ 2 | F1 @ 4 | F1 @ 8 | F1 @ 12 |
|---|---|---|---|---|---|---|---|---|
| B2 | 1-step K=5 L | 0.4343 | 0.274 | 0.287 | 0.486 | 0.519 | 0.519 | 0.519 |
| B3 | 3-step K=5 L | 0.4270 | 0.274 | 0.287 | 0.486 | 0.446 | 0.554 | 0.554 |
| B2 | 1-step K=3 L | 0.4218 | 0.274 | 0.245 | 0.497 | 0.506 | 0.506 | 0.506 |
| B3 | 3-step K=3 L | 0.4032 | 0.274 | 0.245 | 0.497 | 0.380 | 0.544 | 0.544 |
| B2 | 1-step K=5 M | 0.3990 | 0.230 | 0.230 | 0.481 | 0.481 | 0.481 | 0.481 |
| B3 | 3-step K=5 M | 0.3931 | 0.230 | 0.230 | 0.481 | 0.438 | 0.496 | 0.496 |
| B2 | 1-step K=3 M | 0.3857 | 0.230 | 0.199 | 0.472 | 0.472 | 0.472 | 0.472 |
| B3 | 3-step K=3 M | 0.3743 | 0.230 | 0.199 | 0.472 | 0.380 | 0.508 | 0.508 |
| B1 | no retrieval L | 0.2855 | 0.274 | 0.287 | 0.287 | 0.287 | 0.287 | 0.287 |
| B2 | 1-step K=3 S | 0.2787 | 0.100 | 0.124 | 0.358 | 0.358 | 0.358 | 0.358 |
| B2 | 1-step K=5 S | 0.2761 | 0.100 | 0.100 | 0.362 | 0.362 | 0.362 | 0.362 |
| B3 | 3-step K=3 S | 0.2671 | 0.100 | 0.124 | 0.358 | 0.332 | 0.332 | 0.332 |
| B3 | 3-step K=5 S | 0.2445 | 0.100 | 0.100 | 0.362 | 0.291 | 0.294 | 0.294 |
| B1 | no retrieval M | 0.2298 | 0.230 | 0.230 | 0.230 | 0.230 | 0.230 | 0.230 |
| B1 | no retrieval S | 0.0996 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |

## Knobs chosen on the training pool

- B1: 0.5: no retrieval L; 1: no retrieval L; 2: no retrieval L; 4: no retrieval L; 8: no retrieval L; 12: no retrieval L
- B2: 0.5: 1-step K=3 L; 1: 1-step K=5 L; 2: 1-step K=3 L; 4: 1-step K=5 L; 8: 1-step K=5 L; 12: 1-step K=5 L
- B3: 0.5: 3-step K=3 L; 1: 3-step K=5 L; 2: 3-step K=3 L; 4: 3-step K=5 L; 8: 3-step K=5 L; 12: 3-step K=5 L
- B4: 0.5: K=3 L; 1: K=5 L; 2: K=3 L; 4: K=5 L; 8: K=5 L; 12: K=5 L
- B5: 0.5: tau=-0.543 K=3 L; 1: tau=-0.346 K=3 L; 2: tau=-0.054 K=3 L; 4: tau=-0.154 K=5 L; 8: tau=-0.018 K=5 L; 12: tau=-0.018 K=5 L
- B6: 0.5: alpha=0.025; 1: alpha=0.025; 2: alpha=0.025; 4: alpha=0.025; 8: alpha=0.025; 12: alpha=0.025
- B7: 0.5: tau_S=-0.005 tau_M=-0.328; 1: tau_S=-0.005 tau_M=-0.003; 2: tau_S=-0.005 tau_M=-0.328; 4: tau_S=-0.005 tau_M=-0.000; 8: tau_S=-0.005 tau_M=-0.000; 12: tau_S=-0.005 tau_M=-0.000
- B8: 0.5: alpha=0.025 K=3; 1: alpha=0.025 K=5; 2: alpha=0.025 K=3; 4: alpha=0.025 K=5; 8: alpha=0.025 K=5; 12: alpha=0.025 K=5

## Notes per baseline

- B4: Adaptive-RAG classes on validation map to depths {'0': 19, '1': 306, '3': 175} (0 = no retrieval, 1 = single-step, 3 = multi-step).
- B6 (RouteLLM mf): 10,000 battles from the training pool at the fixed node (preferred tier = cheapest reaching the best F1), trained with RouteLLM's own training loop and settings; held-out battle accuracy 0.790. Validation tier shares (S/M/L) at alpha 0.025: [0, 0, 500], at 0.975: [500, 0, 0]. On every budget the training pool picks the smallest alpha, i.e. always L (the router adds nothing over B2's 1-step K=5 L), so B8 equals B4.
- B11: P(answer) of the random policy set by bisection so its mean validation cost matches ours at each budget: 0.5: P 0.000, cost 0.18 vs 0.26; 1: P 0.000, cost 0.31 vs 0.36; 2: P 0.000, cost 1.14 vs 1.30; 4: P 0.088, cost 2.79 vs 2.79; 8: P 0.030, cost 4.19 vs 4.19; 12: P 0.000, cost 4.42 vs 4.53. At 0.5, 1 and 12 even never answering early (P = 0) spends less than ours, so cost is matched as closely as the random policy can.

B5 sweep (K = 5, tier L, B_0 = 12 c_ref):

| tau | F1 | cost | depth |
|---|---|---|---|
| -0.543 | 0.322 | 0.47 | 0.10 |
| -0.411 | 0.365 | 0.76 | 0.27 |
| -0.346 | 0.409 | 0.97 | 0.40 |
| -0.299 | 0.445 | 1.24 | 0.56 |
| -0.263 | 0.455 | 1.48 | 0.70 |
| -0.233 | 0.468 | 1.63 | 0.78 |
| -0.209 | 0.480 | 1.93 | 0.94 |
| -0.188 | 0.496 | 2.16 | 1.07 |
| -0.169 | 0.500 | 2.42 | 1.21 |
| -0.154 | 0.509 | 2.65 | 1.34 |
| -0.140 | 0.512 | 2.86 | 1.45 |
| -0.127 | 0.513 | 3.15 | 1.60 |
| -0.115 | 0.514 | 3.39 | 1.73 |
| -0.103 | 0.522 | 3.62 | 1.85 |
| -0.092 | 0.529 | 3.85 | 1.97 |
| -0.080 | 0.543 | 4.14 | 2.13 |
| -0.067 | 0.541 | 4.43 | 2.29 |
| -0.054 | 0.539 | 4.75 | 2.45 |
| -0.038 | 0.551 | 5.06 | 2.62 |
| -0.018 | 0.555 | 5.54 | 2.88 |

B7 sweep (diagonal of the 20 x 20 grid, B_0 = 12 c_ref):

| tau_S | tau_M | F1 | cost |
|---|---|---|---|
| -0.591 | -0.328 | 0.365 | 0.99 |
| -0.420 | -0.192 | 0.369 | 1.02 |
| -0.345 | -0.141 | 0.370 | 1.04 |
| -0.294 | -0.102 | 0.382 | 1.08 |
| -0.254 | -0.075 | 0.397 | 1.11 |
| -0.224 | -0.055 | 0.407 | 1.17 |
| -0.198 | -0.038 | 0.426 | 1.25 |
| -0.176 | -0.025 | 0.435 | 1.29 |
| -0.157 | -0.016 | 0.434 | 1.33 |
| -0.140 | -0.009 | 0.445 | 1.42 |
| -0.124 | -0.005 | 0.456 | 1.50 |
| -0.106 | -0.003 | 0.467 | 1.60 |
| -0.090 | -0.001 | 0.475 | 1.66 |
| -0.076 | -0.001 | 0.488 | 1.74 |
| -0.063 | -0.000 | 0.503 | 1.83 |
| -0.048 | -0.000 | 0.507 | 1.90 |
| -0.036 | -0.000 | 0.510 | 1.96 |
| -0.024 | -0.000 | 0.515 | 2.05 |
| -0.014 | -0.000 | 0.513 | 2.17 |
| -0.005 | -0.000 | 0.519 | 2.30 |

B9 / B10 per seed (validation AUC):

- B9 ours, tier fixed to L: 0.4465, 0.4457, 0.4482, 0.4494, 0.4446
- B9 ours, tier fixed to M: 0.4092, 0.4032, 0.4078, 0.4089, 0.4106
- B9 ours, tier fixed to S: 0.2767, 0.2755, 0.2762, 0.2700, 0.2829
- B10 ours, depth fixed to 1 with K = 5: 0.4343, 0.4342, 0.4343, 0.4343, 0.4343

## RL agents (B12-B14)

B12 Search-R1, released v0.2 checkpoints (the paper's models), run with its own prompt, loop (at most 4 searches, then one final turn), greedy decoding, top-3 E5 passages from our index and server code; every turn one Kaggle round (`scripts/s13_agents.py`). Cost: each turn's input and output tokens priced as the same-size Qwen2.5 tier (3B as M, 7B as L), plus one retrieval per search.

| Agent | Split | EM | F1 | Cost (c_ref) | Searches | Answered | Published EM |
|---|---|---|---|---|---|---|---|
| 3B GRPO | test_hotpotqa | 0.254 | 0.352 | 2.11 | 1.00 | 0.888 | 0.297 |
| 3B GRPO | test_nq | 0.412 | 0.476 | 1.87 | 0.98 | 0.916 | 0.421 |
| 3B GRPO | val | 0.424 | 0.499 | 1.98 | 0.98 | 0.888 |  |
| 3B PPO | test_hotpotqa | 0.252 | 0.348 | 1.40 | 0.93 | 0.974 | 0.284 |
| 3B PPO | test_nq | 0.362 | 0.439 | 1.27 | 0.92 | 0.976 | 0.406 |
| 3B PPO | val | 0.406 | 0.483 | 1.28 | 0.93 | 0.982 |  |
| 7B GRPO | test_hotpotqa | 0.354 | 0.491 | 11.04 | 1.84 | 0.966 | 0.326 |
| 7B GRPO | test_nq | 0.470 | 0.541 | 6.88 | 1.25 | 0.986 | 0.395 |
| 7B GRPO | val | 0.508 | 0.576 | 8.76 | 1.54 | 0.978 |  |
| 7B PPO | test_hotpotqa | 0.396 | 0.529 | 12.27 | 2.76 | 0.968 | 0.433 |
| 7B PPO | test_nq | 0.498 | 0.579 | 8.24 | 2.05 | 0.996 | 0.480 |
| 7B PPO | val | 0.540 | 0.614 | 9.78 | 2.26 | 0.982 |  |

Reproduction check: NQ and HotpotQA rows against the paper (arXiv 2503.09516v5, Table 2 for PPO; GRPO values from its PPO-vs-GRPO table, taken from a secondary summary and not checked verbatim, so treat the GRPO comparison as indicative only). Ours are 500-question samples of each test set with float16 inference, so differences of a few points are expected (95% interval about ±0.04). Against the PPO rows: 7B is +0.02 on NQ and -0.04 on HotpotQA; 3B is -0.04 on NQ and -0.03 on HotpotQA, so our run sits at or slightly below the paper, at the edge of sampling noise.
In the validation table, '(as run)' scores every answer whatever it cost (the agents are budget-blind); '(hard budget)' scores an episode 0 when it costs more than B_0, as the fixed strategies are in Stage 10.

- B13 AutoSearch: dropped (plan step 5). The repository releases training code only, no checkpoint, and its recipe (verl PPO on multi-A100 nodes) cannot run on two T4s.
- B14 Router-R1: dropped (plan step 5). The released router calls a pool of API-hosted LLMs (NVIDIA / Together keys, paid per token); running it as released needs those services, and re-pointing the pool at our tiers would be a reimplementation of its setting.

## Outcome

On validation our method (0.4370 ± 0.0022) does not beat the strongest simple baselines once they share its budget fallback: B5 confidence stop reaches 0.4369, and several others are within 0.003 (the seed spread of ours is ±0.002). It is well above random actions at the same cost (B11, 0.3399) and far below the oracle (0.6428). Our training code with the tier fixed to L (B9 ours, tier fixed to L: 0.4469 ± 0.0019) is higher than the full controller: with L almost always the best affordable answer, the extra tier choice is something behaviour cloning gets wrong more often than right. Part of that gain is overspending, though: when L is not affordable the restricted mask still forces it, so up to 4.8% of its episodes exceed B_0 (ours 1.6%). These are validation numbers, where the knobs and checkpoints were chosen; Stage 14's test split gives the unbiased comparison.

The Search-R1 agents answer more accurately than any non-oracle method here when cost is ignored (B12 Search-R1 7B PPO (as run): F1 0.614) but are budget-blind and expensive: 9.78 c_ref per question on average, beyond most of the test budgets. Scored under the same hard budget as everything else, the best of them (B12 Search-R1 3B PPO (hard budget)) reaches AUC 0.3338, below ours. Their accuracy also comes from 3B / 7B models trained for search, which our Qwen2.5 tiers are not, so the as-run rows are a reference point rather than a like-for-like comparison.

## Done-when

- [x] every baseline that could be run produces a result row on validation in our format (`reports/stage13/results.csv`, 38 methods; per-question rows in `val_episodes.parquet`)
- [x] RL agents: Search-R1 run and checked against the paper; AutoSearch and Router-R1 documented as dropped

Outputs: reports/stage13/ (results.csv, summary.json, val_episodes.parquet, routellm_mf.pt, fixed_node.json, B9/B10 checkpoints); data/stage13/ (training data, logs, agent trajectories; not in git).
