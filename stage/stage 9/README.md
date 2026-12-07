# Stage 9: Controller network and action masking

**Status: done** (commit 8b311e5) · Report: [reports/STAGE_9_REPORT.md](../../reports/STAGE_9_REPORT.md)

## Why this stage is needed

The controller is the thesis's own contribution: one small network that decides **jointly** how much to
retrieve and which model answers, given the budget. It must never pick a forbidden (over-budget) action,
and its output must stay a valid probability distribution even when a whole branch is forbidden (for example,
no retrieval allowed at depth 3). Getting this right and tested before training avoids silent bugs in Stages 10–12.

## Purpose

- Trunk: Linear(84, 256) -> LayerNorm -> ReLU -> Linear(256, 256) -> LayerNorm -> ReLU.
- Heads: stop (retrieve / answer), K (3 / 5), tier (S / M / L), a reward value head and a cost value head (for RL in Stage 11).
- Combine into 5 actions: log P(RETRIEVE(K)) = log P(retrieve) + log P(K); log P(ANSWER(t)) = log P(answer) + log P(t).
- **Mask after combining**: disallowed actions get log-probability -inf, then a log-softmax over the 5.
- Small initial weights so the starting policy is close to uniform over allowed actions.

## What was expected (done-when)

All unit tests pass: probabilities sum to 1 over allowed actions, masked actions get exactly 0, gradients reach every head, and a forward pass of 4,096 observations takes under 5 ms on a GPU.

## What was done and the outcome

- **90,889 parameters** (plan: about 0.1M).
- All **9 unit tests pass**.
- A forward pass of 4,096 observations takes **0.97 ms** on a Kaggle T4.
- Fixed along the way: Kaggle installed gymnasium 1.4, whose vector-env constructor changed; the simulator now sets its attributes directly and runs under both gymnasium 0.28 and 1.x.

## Departures from the plan

None.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/controller/net.py` | The network, combined masked distribution, `act()` and `dist()` |
| `kaggle/run_stage9.sh` | Runs the tests on a Kaggle GPU for the speed check |
| `tests/test_controller.py` | The 9 unit tests |

## Feeds into

Stage 10 trains this network by behaviour cloning; Stages 11–12 fine-tune it with PPO-Lagrangian; Stage 13's B9/B10 retrain it with a restricted mask.
