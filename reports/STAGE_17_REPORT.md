# Stage 17 report: post-freeze improvement (steps 1-3)

**This stage runs after the Stage 14 test freeze.** The idea it tests came from a Stage 14 ablation
("E4 no query", seeds 0-4), so its test numbers are reported next to the Stage 14 results as a separate,
later run and do not replace them. To keep the run honest: the controller was retrained with new seeds
(5-9), every choice was made on the training pool and validation split only, the decision rule was written
into the code before the test sets were read, and `test` ran once against a hashed manifest
(`scripts/s17_improve.py`; artefacts in `reports/stage17/`).

## What was tried

1. **Controller without the question embedding.** Stage 10 behaviour cloning (same set-valued labels,
   data and hyperparameters) with the 64 question-embedding columns zeroed; no PPO or live fine-tuning
   (the Stage 14 ablations found neither changes test AUC). Five fresh seeds.
2. **Seed ensemble.** The five networks' action probabilities averaged, then the masked argmax.
3. **Per-budget bias.** At each test budget, a stop bias and a small-to-large tier tilt added to the
   ensemble's log-probabilities, picked from a 9 x 9 grid by validation F1; a two-fold split of the
   validation questions (tune on one half, score on the other) checks whether the gain is real.

## Validation (decides what goes to test)

| | Validation AUC |
|---|---|
| Stage 12 final controller (reference) | 0.437 ± 0.002 |
| 1. No query embedding, seeds 5-9 (mean of seeds) | **0.449** (seeds 0.447-0.450) |
| 2. Seed ensemble | 0.447 |
| 3. Ensemble + per-budget bias (tuned on all of validation) | 0.450 |
| 3. Bias gain on the held-out half | **-0.0035** |

Rule fixed before the test run: keep a step only if it raises validation AUC, and keep the bias only if
it also helps on the held-out half. The ensemble lowered validation AUC and the bias did not survive the
held-out check (its +0.003 on the full set is selection noise), so **the primary method is step 1 alone:
the single-network controller without the question embedding, mean of seeds 5-9.** The ensemble rows were
still run and are reported below as rejected alternatives.

## Test (seven test sets, six budgets, one run)

Per-set AUC (area under F1 vs log2 budget, divided by the axis width); baselines from the Stage 14 rows.

| Method | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle | Mean |
|---|---|---|---|---|---|---|---|---|
| Oracle | | | | | | | | 0.556 |
| **Stage 17: no query embedding (primary)** | 0.436 | 0.351 | 0.628 | 0.404 | 0.346 | 0.137 | 0.248 | **0.364 ± 0.001** |
| Stage 17: ensemble (rejected on validation) | 0.437 | 0.352 | 0.630 | 0.404 | 0.343 | 0.138 | 0.252 | 0.365 |
| Stage 17: ensemble + bias (rejected on validation) | 0.438 | 0.350 | 0.627 | 0.395 | 0.352 | 0.133 | 0.250 | 0.364 |
| B9 ours, tier fixed to L | 0.445 | 0.353 | 0.634 | 0.396 | 0.346 | 0.138 | 0.252 | 0.366 |
| B5 confidence stop (best heuristic) | 0.438 | 0.353 | 0.616 | 0.399 | 0.347 | 0.122 | 0.237 | 0.359 |
| Stage 12 final controller | 0.418 | 0.334 | 0.609 | 0.396 | 0.327 | 0.128 | 0.219 | 0.347 |

(The primary row's per-set values are the per-question AUCs averaged over the five seeds; mean ± 95%
t-interval over seeds. Seeds: 0.366, 0.365, 0.364, 0.365, 0.363.)

Paired bootstrap over questions (10,000 resamples), difference in per-question test AUC, Holm-adjusted
across the seven sets (* = p < 0.05):

| Primary vs | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|---|---|---|
| B5 confidence stop | -0.002 | -0.002 | **+0.013*** | +0.005 | -0.001 | **+0.015*** | +0.011 |
| Stage 12 final | **+0.018*** | **+0.018*** | **+0.020*** | +0.008 | **+0.019*** | **+0.009*** | **+0.030*** |

Cost and budget: mean cost 2.50 c_ref per question (B5 2.57, Stage 12 2.29); 0.29% of answers over budget
(B5 0.29%). F1 by budget against B5: equal at 0.5-2 x c_ref, +0.025 at 4 x c_ref (0.437 vs 0.412), level
at 8-12 x c_ref.

## Findings

- Removing the question embedding, chosen on validation and confirmed with fresh seeds, gives a controller
  that **beats every heuristic baseline on mean test AUC** (0.364 vs B5's 0.359), is **significantly better
  than B5 on TriviaQA and MuSiQue and not significantly worse on any set**, and is significantly better than
  the Stage 12 controller on 6 of 7 sets. The gain sits at the middle budget (4 x c_ref), where choosing
  depth and tier per question matters most.
- B9 (our network with the tier fixed to L) still has a slightly higher mean (0.366), but it overspends on
  2.0% of answers against 0.29%: the full controller keeps to the budget, B9 trades that for F1.
- Steps 2 and 3 add nothing: on test the ensemble (0.365) and the tuned bias (0.364) are level with the
  single networks, as validation predicted. Per-budget tuning is not what separates the controller from the
  baselines; the input features are.
- The large gap to the oracle (0.556) remains.

## Reproduce

    python scripts/s17_improve.py train --seed=5     # ... --seed=9 (about 2-3 min each, CPU)
    python scripts/s17_improve.py tune                # about 10 min
    python scripts/s17_improve.py freeze
    python scripts/s17_improve.py test                # refuses to run twice or after any change

Checkpoints, tuning decisions, the manifest, the per-question test rows and the summary are in
`reports/stage17/`.
