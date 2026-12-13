# Stage 14: Evaluation runs and experiments

**Status: done** · Code in `code/` · Full report: `reports/STAGE_14_REPORT.md`

## Why this stage is needed

Every number before this stage is on the validation split, which was used to choose checkpoints and baseline
settings, so it is optimistic for everyone. The thesis needs numbers on **held-out test questions**, produced
by one runner from frozen checkpoints and frozen code, so that no result can be nudged after seeing it.

## Purpose

- One runner (`scripts/s14_eval.py`) that writes one row per (method, seed, test set, question, budget) in the
  plan's format: method, seed, dataset, qid, budget, answer, EM, F1, depth, tier, cost, tokens, calls,
  latency, violated (plus hard F1, searches and the answered node).
- Every method on the 7 test sets (3,125 questions) at the 6 test budgets, 5 seeds for trained methods.
- The planned experiments E1-E7 and the variants they need: six fixed-budget policies (E2), ten
  behaviour-cloning ablations and two PPO ablations (E4), and a re-pricing of every policy (E6).
- **Freeze**: `s14_eval.py freeze` hashes the code, configs and prompts; every test run refuses to start if
  anything changed, and records the hash of each checkpoint it reads.

## What is expected (done-when)

Every cell of the planned result tables has data.

## Outcome

- Done. Rows come from replaying the outcome cache (Stage 7 showed 99.2% identical answers to live runs);
  tokens and calls reproduce every cached cost exactly; latency is an estimate from logged batch times.
- **E1:** our controller reaches a mean test AUC of 0.347 ± 0.003; the best baseline (B5 confidence stop)
  0.359, our network with the tier fixed to L 0.366, the oracle 0.556. On validation ours and B5 were tied.
- **E2:** one budget-conditioned policy is 0.015 F1 below six per-budget policies on average and keeps
  working outside its training range (0.35x and 16x c_ref).
- **E3:** search depth follows the budget, not difficulty (2.00 / 2.01 / 2.00 searches on 2/3/4-hop MuSiQue).
- **E4:** removing the budget input costs 0.012 AUC; removing the 64 question-embedding features *raises*
  test AUC to 0.364 (validation agrees: 0.448 vs 0.437), pointing to memorisation of training questions;
  PPO with a fixed penalty or from scratch gives the same test AUC (0.347).
- **E5:** the drop from the two training datasets to the five unseen ones is no larger than the baselines'.
- **E6:** re-pricing with Fireworks size bands or GPU-seconds barely changes the ranking. BM25 and a 72B
  tier were not run (lite profile).
- **E7:** 30 decision traces (easy, hard, failed) in `reports/stage14/traces.md`.
- **B12 Search-R1** was run on all seven test sets (five Kaggle rounds driven through the Kaggle API):
  7B agents reach about 0.50 F1 unconstrained but spend about 10x c_ref per question.
