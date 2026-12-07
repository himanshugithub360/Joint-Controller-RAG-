# Stage 15: Statistics, figures and tables

**Status: not started** · No code yet

## Why this stage is needed

Raw CSVs are not results. Differences of a few F1 points can be noise, especially with 500-question test
samples and five seeds. This stage turns the Stage 14 CSVs into thesis tables and figures **with honest
uncertainty**, and generates them by script so no number in the thesis is ever typed by hand.

## Purpose

- Mean and 95% confidence interval across the 5 seeds for every trained method.
- Paired bootstrap per dataset (10,000 resamples of questions): ours vs the strongest baselines, on F1 at each budget and on AUC, with Holm correction across datasets.
- Figures: F1–cost curves per dataset group (RL agents as points, oracle dashed), depth and tier mix by MuSiQue hops, ablation bars, λ and cost over training.
- Tables as LaTeX: main results, efficiency (tokens, calls, latency), search behaviour, ablations, reproduction of prior agents.
- One paragraph per hypothesis: supported, partly supported or not supported, with the number.

## What is expected (done-when)

`make tables figures` rebuilds every table and figure from the CSVs on a clean checkout.

## Outcome

Not run yet.
