# Stage 14: Evaluation runs and experiments

**Status: not started** · No code yet (`code/` will be filled when the stage is built)

## Why this stage is needed

Every number so far is on the validation split, which was used to choose checkpoints and baseline
settings, so it is optimistic for everyone. The thesis needs numbers on **held-out test questions**, produced
by one runner from frozen checkpoints and frozen code, so that no result can be nudged after seeing it.

## Purpose

- One evaluation runner that loops over (method, dataset, budget, seed) and writes one CSV row per question:
  method, seed, dataset, qid, budget, answer, EM, F1, depth, tier, cost, tokens, calls, latency, over-budget.
- Our controller on all seven test sets at the six test budgets, five seeds; cache baselines from the test cache; RL agents once.
- The planned experiments:

| ID | Question |
|---|---|
| E1 | Does joint control win at matched cost? (all methods, all test sets, all budgets) |
| E2 | Does one budget-conditioned policy work at every budget, including outside the training range? |
| E3 | Is spend allocated by difficulty (MuSiQue hops, Adaptive-RAG class)? |
| E4 | Which parts matter? (ablations: budget input, shared trunk, mask, Lagrangian, BC start, feature groups, Stage 12) |
| E5 | Does it generalise from NQ/HotpotQA to five unseen datasets? |
| E6 | Is it robust (BM25 retriever, secondary prices, GPU-seconds)? |
| E7 | What does it do? (30 decision traces) |

- **Freeze**: once test runs start, no change to code, prompts or checkpoints.

## What is expected (done-when)

Every cell of the planned result tables has data.

## Outcome

Not run yet. The validation results (Stage 13) suggest ours will tie the strongest simple heuristics on the lite profile; test decides.
