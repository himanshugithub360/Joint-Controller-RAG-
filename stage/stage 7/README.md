# Stage 7: Simulator, oracle and the faithfulness gate

**Status: done** (commit 3457f68) · Report: [reports/STAGE_7_REPORT.md](../../reports/STAGE_7_REPORT.md)

## Why this stage is needed

The cache from Stage 6 is only useful if a policy trained on it behaves the same when run for real.
This stage turns the cache into a fast environment, defines the hard-budget rule (the action mask), and
then **proves** the simulator is faithful by running the same episodes live and comparing. It also
computes the oracle, the best possible score at each budget, which is both the upper bound for every method and
the teacher for behaviour cloning.

## Purpose

- A vectorised Gymnasium environment: at each step the controller picks RETRIEVE(K = 3 or 5) or ANSWER(S, M or L); ANSWER ends the episode with reward = F1; each step's cost is charged against B_0.
- The **action mask**: an action is allowed only if its estimated (95th-percentile) cost, plus the cheapest answer afterwards, fits the remaining budget. ANSWER(S) is the fallback when nothing else fits.
- The **oracle**: for each question and budget, the best F1 over every within-budget path and tier, cheapest among ties.
- The **faithfulness gate**: the same episodes in the simulator and live must agree.

## What was expected (done-when)

The gate passes (identical answers on >= 99% of episodes, mean cost difference < 1%), and the simulator runs >= 10,000 steps per second on one core.

## What was done and the outcome

- Simulator speed: **1.75 million steps per second** on one thread.
- 100,000 masked-oracle labels for behaviour cloning (training-pool F1 0.70).
- **Faithfulness gate passes**: 99.20% identical answers and 0.02% cost difference over 1,500 live validation episodes. The mismatches come only from GPU batch nondeterminism (9 tier answers and 3 helper sub-queries).

## Departures from the plan

- **Budget guarantee test**: "cost never exceeds B_0" holds with upper-bound (maximum) cost estimates in the mask. With the planned 95th-percentile estimates, random policies overspend in at most 1.6% of episodes, which later stages report as the over-budget share.
- **Mask at 1 x c_ref** allows almost no retrieval, so the masked oracle's F1 there is 0.358 against 0.557 unmasked.
- **Live runs**: Kaggle has no live servers, so the simulator's actions were replayed in three Kaggle rounds (one per depth) with fresh searches on the workstation in between.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/env/arrays.py` | Cache -> dense arrays per (question, node, tier) |
| `src/budgetrag/env/mask.py` | Hard-budget action mask |
| `src/budgetrag/env/sim.py` | Vectorised simulator (`rollout`, `VecBudgetRAGEnv`) |
| `src/budgetrag/env/oracle.py` | Best within-budget path per question and budget |
| `src/budgetrag/env/policies.py` | Seeded random policies |
| `scripts/s07_sim.py` | Speed test, oracle labels and curves, report |
| `scripts/s07_gate.py` | Faithfulness gate: simulator vs live |
| `tests/test_env.py` | Budget, episode length and oracle invariants |

## Feeds into

Every training and evaluation from Stage 10 on runs in this simulator; the oracle is the upper line in every results table.
