# Stage 4: Pilot run and the tier-gap gate

**Status: done** (commit 6d0e2f0) · Report: [reports/STAGE_4_REPORT.md](../../reports/STAGE_4_REPORT.md)

## Why this stage is needed

Routing between models only matters if the models are meaningfully different. If the small and large
models scored about the same, the controller would have nothing to learn about tiers, and the expensive
cache build (Stage 6) would be wasted. This stage is a **gate**: a rule decided before looking at results,
checked on a small pilot before any expensive work starts. It also measures how long the full cache build will take.

## Purpose

- Run 9 configurations on validation: 3 tiers x {no retrieval, one top-3 retrieval, fixed 3-step retrieval}.
- Apply the gate: with top-3 retrieval, F1(M) - F1(S) >= 3 points and F1(L) - F1(M) >= 3 points. If it fails, swap a tier and re-run.
- Check that retrieval helps on HotpotQA for every tier (otherwise the prompts are broken).
- Run the full Stage 6 decision tree on 500 training questions to project the cache's GPU cost.
- Confirm the retrieval sizes K = {3, 5}.

## What was expected (done-when)

The gate passes, and the projected cache build fits the available GPU time.

## What was done and the outcome

- **Attempt 1** (S = 1.5B, M = 3B, L = 7B): gaps +2.1 and +3.5, **fail** (S too close to M).
- **Attempt 2** (S = **0.5B**): gaps +11.4 and +3.5, **pass**. The final lite tiers are S = Qwen2.5-0.5B, M = 3B, L = 7B.
- Retrieval helps every tier on HotpotQA.
- The cost pilot projected 48.1 T4 GPU-hours for the full cache, within budget (the real build took 40.9 + 2.8 reused).

## Departures from the plan

- **The gate rule was bent, openly**: Stage 3 had already shown the 1.5B-3B gap was small, so the 0.5B fallback was run in the same pass rather than after looking. Both attempts are reported.
- The plan's fallbacks (S -> 1.5B, L -> 72B) were for full-size tiers; the lite fallbacks are S -> 0.5B, L -> 14B.
- **Helper model**: sub-queries and tentative answers are written by Qwen2.5-1.5B, pinned separately from the tiers, so the tree stays identical whichever tier answers.
- The pilot ran as **three Kaggle rounds** with E5 retrieval on the workstation between them, because depth-d sub-queries need depth d-1's passages.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/cache/tree.py` | The 15-node decision tree of one question |
| `scripts/s04_pilot.py` | Builds each round's jobs, scores the 9 configurations, applies the gate, projects cost |
| `kaggle/run_jobs.py` | Generic Kaggle job runner used from here on |
| `kaggle/run_stage4.sh` | Runs the pilot rounds, two one-GPU tiers at a time |
| `tests/test_tree.py` | Tree shape and job builder |

## Feeds into

Fixes the model tiers for the rest of the project; Stage 5 prices the pilot's calls; Stage 6 builds the same tree for every question.
