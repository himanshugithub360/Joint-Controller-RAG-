# Stage 15 report: statistics, figures and tables

Every number below is computed by `scripts/s15_stats.py` from `reports/stage15/data/` (the Stage 14 per-question results, averaged over seeds), and every table and figure is rebuilt by `python scripts/s15_stats.py all` (or `make tables figures report`).

Statistics: mean and 95% t-interval over the five seeds for trained methods; paired bootstrap over questions (10,000 resamples) on per-question AUC and on F1 at each budget, Holm-corrected across the seven test sets. The plan names hypotheses H1-H5 without stating them; they are read here from the thesis objectives and experiments E1-E5.

## Hypotheses

**H1 (E1, Objective 3) - joint control beats depth-only and routing-only baselines at matched cost: partly supported.** Our controller's mean test AUC is 0.347 (95% CI ±0.004). It is above 1 of the 6 depth-only baselines (B1-B5, B10) and 3 of the 5 routing-only ones (B6, B7, B9 S/M/L). Against the strongest baseline, B5 confidence stop (0.359), the paired bootstrap finds ours significantly worse on 3 and significantly better on 0 of the seven test sets (Holm, p < 0.05).

**H2 (E2, Objective 2) - one budget-conditioned policy is as good as one policy per budget and works outside the training range: partly supported.** It is within 0.01 F1 of the per-budget policy at 2 of 6 budgets (mean difference -0.015, worst -0.030). Outside the training range it still answers sensibly: F1 0.202 at 0.35 x c_ref and 0.415 at 16 x c_ref, against 0.244 and 0.417 at the range ends.

**H3 (E3, Objective 4) - spend rises with question difficulty: not supported.** At 4 x c_ref our controller searches 2.00, 2.01, 2.00 times on 2-, 3- and 4-hop MuSiQue questions (Spearman rho = -0.00, p = 0.98, 500 questions); its depth follows the budget, not the question.

**H4 (E4) - every component contributes: partly supported.** Removing a part lowers the test AUC beyond its 95% CI for 3 of 12 parts (no budget input, no complexity features, no progress features); 8 make no difference within the interval (no evidence features, no confidence features, no shared trunk, no action mask (hard F1), BC only (no PPO, no live), no live fine-tuning, PPO, fixed penalty for Lagrangian, PPO from scratch (no BC)); and 1 variant(s) score higher than the full controller (no query embedding).

**H5 (E5) - the controller generalises from NQ/HotpotQA to unseen datasets: partly supported.** It keeps 62% of the oracle's AUC on the five unseen sets against 62% in-domain (B5 confidence stop: 64% and 66%), so it loses no more than the baselines on new domains, but it does not close its gap to them either.

## Main result (test AUC, 95% CI over seeds)

| Method | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle | Mean |
|---|---|---|---|---|---|---|---|---|
| Oracle | 0.649 | 0.555 | 0.783 | 0.592 | 0.584 | 0.290 | 0.440 | 0.556 |
| Ours | 0.418 | 0.334 | 0.609 | 0.396 | 0.327 | 0.128 | 0.219 | 0.347 ± 0.004 |
| Ours w/o query emb. | 0.436 | 0.351 | 0.627 | 0.403 | 0.346 | 0.137 | 0.249 | 0.364 ± 0.001 |
| B1 no retrieval | 0.277 | 0.265 | 0.492 | 0.181 | 0.318 | 0.121 | 0.167 | 0.260 |
| B2 single-step | 0.443 | 0.343 | 0.629 | 0.382 | 0.325 | 0.121 | 0.253 | 0.357 |
| B3 fixed 3-step | 0.423 | 0.340 | 0.601 | 0.378 | 0.338 | 0.125 | 0.241 | 0.349 |
| B4 Adaptive-RAG depth | 0.443 | 0.348 | 0.620 | 0.381 | 0.350 | 0.126 | 0.237 | 0.358 |
| B5 confidence stop | 0.438 | 0.353 | 0.616 | 0.399 | 0.347 | 0.122 | 0.237 | 0.359 |
| B6 RouteLLM tier | 0.440 | 0.346 | 0.630 | 0.381 | 0.324 | 0.118 | 0.238 | 0.354 |
| B7 FrugalGPT cascade | 0.429 | 0.338 | 0.619 | 0.376 | 0.309 | 0.118 | 0.224 | 0.344 |
| B8 B4 depth + B6 tier | 0.443 | 0.348 | 0.620 | 0.381 | 0.350 | 0.126 | 0.237 | 0.358 |
| B9 ours, tier S | 0.253 | 0.188 | 0.373 | 0.332 | 0.235 | 0.065 | 0.097 | 0.220 ± 0.001 |
| B9 ours, tier M | 0.402 | 0.304 | 0.569 | 0.380 | 0.287 | 0.117 | 0.172 | 0.319 ± 0.002 |
| B9 ours, tier L | 0.445 | 0.353 | 0.634 | 0.396 | 0.346 | 0.138 | 0.252 | 0.366 ± 0.002 |
| B10 ours, depth 1 | 0.440 | 0.346 | 0.630 | 0.381 | 0.324 | 0.118 | 0.238 | 0.354 ± 0.000 |
| B11 random | 0.334 | 0.260 | 0.491 | 0.354 | 0.276 | 0.100 | 0.168 | 0.283 ± 0.004 |

## Significance (paired bootstrap, per-question AUC)

Difference in mean per-question test AUC; * = Holm-adjusted p < 0.05 across the seven sets. F1 at each budget: `reports/stage15/tables/significance.csv`.

| Comparison | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|---|---|---|
| Ours vs B8 B4 depth + B6 tier | -0.025* [-0.039, -0.011] | -0.015* [-0.026, -0.004] | -0.011 [-0.023, +0.002] | +0.015* [+0.004, +0.025] | -0.023 [-0.043, -0.004] | +0.002 [-0.005, +0.010] | -0.018 [-0.041, +0.004] |
| Ours vs B9 ours, tier L | -0.027* [-0.039, -0.014] | -0.020* [-0.030, -0.010] | -0.025* [-0.035, -0.015] | +0.000 [-0.010, +0.010] | -0.019* [-0.030, -0.008] | -0.010* [-0.018, -0.002] | -0.033* [-0.060, -0.009] |
| Ours vs B5 confidence stop | -0.020* [-0.032, -0.009] | -0.020* [-0.031, -0.009] | -0.007 [-0.016, +0.003] | -0.003 [-0.011, +0.006] | -0.020* [-0.032, -0.009] | +0.006 [-0.001, +0.013] | -0.019 [-0.038, -0.002] |
| Ours w/o query emb. vs B5 confidence stop | -0.002 [-0.011, +0.007] | -0.002 [-0.012, +0.008] | +0.012* [+0.004, +0.019] | +0.005 [-0.005, +0.014] | -0.001 [-0.011, +0.009] | +0.016* [+0.008, +0.024] | +0.012 [-0.007, +0.030] |

## Routing: PGR (plan definition, lite tiers)

Weak = `1-step K=3 M` (3B, single-step), strong = `3-step K=3 L` (7B, three steps; the plan's 32B is the full profile). PGR is computed only at budgets where the strong strategy beats the weak by more than 0.02 F1 (0.5,1,2,8,12 x c_ref); CPT = share of large-tier answers at the smallest such budget reaching 50% / 80% of the gap.

| Method | APGR | CPT(50%) | CPT(80%) |
|---|---|---|---|
| Oracle | 4.88 | 0.13 | 0.13 |
| Ours | 0.79 | 0.73 | 0.73 |
| Ours w/o query emb. | 1.06 | 0.86 | 0.86 |
| B1 no retrieval | -0.75 | 0.86 | 0.86 |
| B2 single-step | 0.94 | 0.86 | 0.86 |
| B3 fixed 3-step | 1.05 | 0.86 | 0.86 |
| B4 Adaptive-RAG depth | 1.05 | 0.86 | 0.86 |
| B5 confidence stop | 1.09 | 0.86 | 0.86 |
| B6 RouteLLM tier | 0.84 | 0.86 | 0.86 |
| B7 FrugalGPT cascade | 0.51 | 0.95 | 0.95 |
| B8 B4 depth + B6 tier | 1.05 | 0.86 | 0.86 |
| B9 ours, tier S | -1.89 | - | - |
| B9 ours, tier M | 0.17 | - | - |
| B9 ours, tier L | 1.20 | 1.00 | 1.00 |
| B10 ours, depth 1 | 0.84 | 0.86 | 0.86 |
| B11 random | -0.32 | - | - |

## Outputs

- Tables (LaTeX, booktabs): `reports/stage15/tables/` - `ablations.tex`, `agents.tex`, `efficiency.tex`, `hypotheses.tex`, `main_auc.tex`, `main_f1_budget.tex`, `search.tex`, `significance.tex`
- Figures (PDF): `reports/stage15/figures/` - `e3_musique_hops.pdf`, `e4_ablations.pdf`, `f1_cost_in_domain.pdf`, `f1_cost_unseen.pdf`, `ppo_training.pdf`
- Data: `reports/stage15/data/questions.parquet`, `seeds.parquet` (from Stage 14, by `s15_stats.py data`)

## Done-when check

- `python scripts/s15_stats.py all` rebuilds every table, figure and this report from `reports/stage15/data/`: **yes**
- Hypotheses H1-H5 each answered with numbers: **yes**
