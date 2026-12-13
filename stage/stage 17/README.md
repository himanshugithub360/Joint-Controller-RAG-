# Stage 17: Post-freeze improvement (no query embedding)

**Status: done (after the Stage 14 freeze; reported separately)** · Code in `code/` · Full report: `reports/STAGE_17_REPORT.md`

## Why this stage is needed

The Stage 14 ablations showed that the controller does better without the 64 question-embedding
features, which let it memorise training questions. Since that came from the test-set ablations, the
idea has to be confirmed in a fresh, separately frozen run before it can be claimed.

## Purpose

1. Retrain the controller without the question embedding with fresh seeds (5-9).
2. Try a seed ensemble.
3. Try a per-budget bias (stop and tier) tuned on validation, the same per-budget tuning the baselines had.

Every choice is made on the training pool and validation split; the decision rule is written into the
code before the test sets are read; the test sets are run once against a hashed manifest.

## What is expected (done-when)

One frozen test run of the method chosen on validation, reported next to (not instead of) Stage 14.

## Outcome

- Validation chose step 1 alone (0.449 vs 0.437 for Stage 12); the ensemble lowered validation AUC and
  the bias did not survive a held-out-half check.
- Test AUC **0.364 ± 0.001**, above every heuristic baseline (B5 confidence stop 0.359): significantly
  better on TriviaQA and MuSiQue, not significantly worse on any set; better than the Stage 12 controller
  on 6 of 7 sets. The gain is at the middle budget (4 x c_ref: F1 0.437 vs 0.412).
- B9 (tier fixed to L) has 0.366 but overspends on 2.0% of answers against 0.29%.
