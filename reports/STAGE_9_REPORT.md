# Stage 9 report: controller network and action masking

## Network (`src/budgetrag/controller/net.py`)

- Trunk: Linear(84, 256) → LayerNorm → ReLU → Linear(256, 256) → LayerNorm → ReLU (orthogonal init, ReLU gain).
- Heads on the trunk: stop (retrieve, answer), K (3, 5), tier (S, M, L), reward value, cost value.
- The 5 action log-probabilities, in the simulator's order [RETRIEVE(3), RETRIEVE(5), ANSWER(S), ANSWER(M), ANSWER(L)]:
  log P(RETRIEVE(K)) = log P(retrieve) + log P(K), log P(ANSWER(t)) = log P(answer) + log P(t).
- Masking after combining: disallowed actions set to −inf, then log-softmax over the 5, so the distribution stays
  valid when a whole branch is masked (RETRIEVE at depth 3, or every tier over budget).
- Policy heads start orthogonal with gain 0.01: the first policy is close to uniform over the allowed actions
  (1/4, 1/4, 1/6, 1/6, 1/6 with nothing masked; 1/3 each tier when RETRIEVE is masked).
- **Parameters: 90,889** (plan: about 0.1M).
- `act()` samples (or takes the argmax) from the masked distribution; `dist()` returns a torch Categorical for
  Stage 10 and 11. The OmniSafe actor-critic wiring is Stage 11's.

## Tests (`tests/test_controller.py`, 9 tests)

| Test | Result |
|---|---|
| Probabilities sum to 1 over allowed actions (4,096 observations, every mask the simulator can produce) | pass |
| Masked actions have probability exactly 0 | pass |
| A whole branch masked (no RETRIEVE, no tier, a single action) stays a valid distribution; sampled actions are allowed | pass |
| Combination equals the product of the factored heads | pass |
| Initial policy within 0.02 of uniform over allowed actions | pass |
| Gradients reach every parameter (policy loss + both value losses) | pass |
| Plays full simulator episodes on 84-dim observations without a masked action | pass |
| **Forward pass of 4,096 observations under 5 ms on GPU** | **0.966 ms on a Kaggle T4** (0.847 ms in the first run) |
| CPU timing (reported only) | 11–15 ms |

The GPU run is `kaggle/run_stage9.sh` (Kaggle, torch 2.11 + CUDA 13, under a minute of GPU time). All 9 pass there;
locally (CPU) 8 pass and the GPU test skips. Full suite: 99 passed, 1 skipped (that GPU test).

## Fixed along the way

The first Kaggle run installed gymnasium 1.4, whose `VectorEnv.__init__` takes no arguments, so the Stage 7
simulator could not be built there. The simulator now sets the vector-env attributes itself and runs under
gymnasium 0.28 (local) and 1.x (checked in a scratch environment: 26 env, feature and controller tests pass).
