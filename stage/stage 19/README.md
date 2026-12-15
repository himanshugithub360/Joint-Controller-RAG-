# Stage 19: Twice the training data (post-freeze)

**Status: done (after the Stage 14, 17 and 18 freezes; adopted as the primary method)** · Code in `code/` · Full report: `reports/STAGE_19_REPORT.md`

## Why this stage is needed

Every controller so far learned from the same 5,000 training questions, and Stage 18 showed that answer
correctness is hard to predict from transferable features. More examples are the most direct remedy to
test: does doubling the training questions move the Stage 17 controller?

## Purpose

- 5,000 new NQ + HotpotQA training questions (the next slice of the Stage 1 permutation, no overlap with
  any earlier split) and their full outcome cache, built as in Stages 2, 6 and 8 (three Kaggle rounds).
- Oracle set labels for them (20 budgets each, new seed), joined to Stage 10's labels.
- The Stage 17 controller retrained on 10,000 questions with fresh seeds 10-14; a rule fixed in advance:
  adopt only if mean validation AUC beats Stage 17's 0.4489.

## What is expected (done-when)

One frozen test run, reported next to Stage 17 and B5, with the adoption decided on validation.

## Outcome

- Cache: 225,000 rows, 30.8 Kaggle GPU-hours; its outcome profile matches the validation split.
- Validation AUC 0.4513 (seeds 0.4506-0.4518), every seed above Stage 17's mean: **adopted**.
- Test: **0.366 ± 0.0003** vs Stage 17 0.364 (higher on 4 sets, none significant after Holm) and B5 0.359
  (significantly better on TriviaQA and MuSiQue, not worse on any set). The gain sits at the large budgets.
- More data of the same kind gives a small, consistent gain at a high cost; with Stage 18 this points to
  the observation, not the data size or learning method, as the limit.
