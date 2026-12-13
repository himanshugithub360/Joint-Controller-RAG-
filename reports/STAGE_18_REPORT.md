# Stage 18 report: value-model controller (post-freeze, step 5)

**Runs after the Stage 14 and Stage 17 freezes; reported next to them.** Script `scripts/s18_value.py`;
artefacts in `reports/stage18/`.

## Idea

The outcome cache stores the F1 of every tier at every node, so instead of imitating the oracle (Stage 10)
or learning from reward (Stage 11), the controller can **predict outcomes and plan**:

- **Predictor.** An MLP (two 256-unit layers) reads a node's 18 transferable features (complexity,
  evidence, confidence, progress; no question embedding, no budget) and predicts the F1 of each of the 3
  tiers at the node and at each node reachable from it (15 retrieval suffixes x 3 tiers; suffixes deeper
  than the tree masked). Squared error on the training pool, early stopping on validation loss; five
  seeds (0-4; the model is new). Validation squared error 0.177 against 0.212 for a constant prediction:
  the transferable features predict outcomes only weakly.
- **Planner.** At each step, every plan (a retrieval suffix, then a tier) gets a cost estimate from
  per-depth action-cost statistics of the training pool; plans whose estimate exceeds the budget left are
  dropped; the first action of the plan with the highest predicted F1 is taken (RETRIEVE only if its best
  plan beats answering now by a margin delta), and it replans at the next step. The simulator's mask still
  applies.
- **Two global knobs on validation:** the cost statistic (mean, 75th, 90th, 95th percentile) and delta
  (-0.03 ... +0.05).

Stage 8's evidence and confidence groups already contain the difficulty signals proposed as step 6
(passages a search adds, overlap with earlier evidence, score gap, whether the tentative answer changed),
so no new features were built.

## Validation (decides)

Validation AUC, mean of five seeds:

| Cost statistic | delta -0.03 | -0.02 | -0.01 | 0 | 0.01 | 0.02 | 0.03 | 0.05 |
|---|---|---|---|---|---|---|---|---|
| mean | 0.440 | 0.440 | 0.440 | 0.438 | 0.438 | 0.437 | 0.436 | 0.434 |
| 75th pct | 0.441 | 0.441 | 0.441 | 0.439 | 0.438 | 0.437 | 0.437 | 0.434 |
| **90th pct** | **0.445** | 0.445 | 0.445 | 0.443 | 0.442 | 0.440 | 0.438 | 0.434 |
| 95th pct | 0.442 | 0.441 | 0.441 | 0.439 | 0.438 | 0.436 | 0.435 | 0.433 |

Chosen: 90th percentile, delta -0.03 (the grid is flat below 0, so a wider grid would not change the
decision). Validation AUC **0.445** (seeds 0.443-0.447), below Stage 17's 0.449. Rule fixed before the
test run: Stage 18 becomes the primary method only if its validation AUC is above Stage 17's. **It is not;
Stage 17 stays the primary method.** As the rule also states, the test sets were run once anyway.

## Test (one run; not the primary method)

| Method | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle | Mean |
|---|---|---|---|---|---|---|---|---|
| Stage 18 value planner | 0.440 | 0.352 | 0.624 | 0.406 | 0.350 | 0.133 | 0.256 | 0.366 ± 0.002 |
| Stage 17 (primary) | 0.436 | 0.351 | 0.628 | 0.404 | 0.346 | 0.137 | 0.248 | 0.364 ± 0.001 |
| B5 confidence stop | 0.438 | 0.353 | 0.616 | 0.399 | 0.347 | 0.122 | 0.237 | 0.359 |

Paired bootstrap, Holm across the seven sets: Stage 18 vs Stage 17, no significant difference on any set
(-0.005 to +0.007). Stage 18 vs B5: significantly better on Bamboogle (+0.019) and MuSiQue (+0.011), not
worse on any. Mean cost 2.66 c_ref, 0.29% of answers over budget, 1.47 searches per question, large tier on
87% of answers.

## Findings

- Planning with predicted outcomes matches the Stage 17 controller on test (0.366 vs 0.364, no
  significant difference) but not on validation, so by the rule fixed in advance it is not adopted.
  Switching to it now would be choosing on test.
- The predictor explains little of the variance in F1 (squared error 0.177 vs 0.212): from features that
  transfer across questions, whether an answer will be right is hard to predict. This, not the training
  method, is the limit shared by imitation, RL and planning here, and it is why all of them sit near 0.36
  while the oracle reaches 0.556.
- The planner answers with the large tier 87% of the time: when outcomes are hard to predict, the safest
  plan is the strongest model, which is why B9 (tier fixed to L) is also near the top.

## Reproduce

    python scripts/s18_value.py train --seed=0     # ... --seed=4, about 30 s each (CPU)
    python scripts/s18_value.py tune               # about 15 min
    python scripts/s18_value.py freeze
    python scripts/s18_value.py test               # refuses to run twice or after any change
