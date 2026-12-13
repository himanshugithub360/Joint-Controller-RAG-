# Stage 18: Value-model controller (post-freeze)

**Status: done (after the Stage 14 and 17 freezes; negative result, not adopted)** · Code in `code/` · Full report: `reports/STAGE_18_REPORT.md`

## Why this stage is needed

The cache holds the outcome of every path and tier, so a controller can learn to predict outcomes and plan
with the predictions instead of imitating the oracle or learning from reward. This stage tests whether that
beats the Stage 17 controller.

## Purpose

- An outcome predictor from 18 transferable node features (no question embedding, no budget).
- A planner that takes the first action of the best predicted plan whose estimated cost fits the budget.
- Two global knobs chosen on validation; a rule fixed in advance: adopt only if validation AUC beats Stage 17.

## What is expected (done-when)

One frozen test run, reported next to Stage 17, with the adoption decided on validation.

## Outcome

- Validation AUC 0.445 < Stage 17's 0.449: **not adopted**; Stage 17 stays the primary method.
- Test (run once anyway): 0.366 ± 0.002, level with Stage 17 (0.364; no set significantly different) and
  above B5 (0.359; better on Bamboogle and MuSiQue).
- The predictor explains little of the variance in F1 (squared error 0.177 vs 0.212 for a constant): from
  transferable features, answer correctness is hard to predict, which limits every method here.
