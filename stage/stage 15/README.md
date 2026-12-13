# Stage 15: Statistics, figures and tables

**Status: done** · Code in `code/` · Full report: `reports/STAGE_15_REPORT.md`

## Why this stage is needed

Raw CSVs are not results. Differences of a few F1 points can be noise, especially with 500-question test
samples and five seeds. This stage turns the Stage 14 rows into thesis tables and figures **with honest
uncertainty**, and generates them by script so no number in the thesis is ever typed by hand.

## Purpose

- Mean and 95% t-interval across the 5 seeds for every trained method.
- Paired bootstrap per test set (10,000 resamples of questions): ours vs B8, B9 (tier L) and the strongest
  baseline, on per-question AUC and on F1 at each budget, Holm-corrected across the seven test sets.
- Figures: F1-cost curves (in-domain and unseen sets, RL agents as points, oracle dashed), depth and tier
  mix by MuSiQue hops, ablation bars, Lagrange multiplier and spend over PPO training.
- LaTeX tables: main AUC, F1 per budget, efficiency, search behaviour (SD, SE, OSR), ablations, significance,
  reproduction of Search-R1.
- One paragraph per hypothesis H1-H5 (read from the thesis objectives and E1-E5, since the plan names them
  without stating them): supported, partly supported or not supported, with the number.

## What is expected (done-when)

`make tables figures` (or `python scripts/s15_stats.py all`) rebuilds every table and figure on a clean
checkout.

## Outcome

- Done. `s15_stats.py data` compresses the Stage 14 rows into `reports/stage15/data/` (committed, 10 MB), so
  `all` rebuilds 7 tables, 5 figures and the report from a fresh clone.
- H1 partly supported (ours significantly below B5 on 3 of 7 sets, never above); H2 partly supported;
  H3 not supported (Spearman rho = 0.00 between hops and searches); H4 partly supported (3 of 12 parts
  matter, the query embedding hurts); H5 partly supported (62% of the oracle on unseen and in-domain sets).
- The variant without the query embedding is significantly better than B5 on TriviaQA and MuSiQue and level
  elsewhere.
