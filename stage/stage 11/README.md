# Stage 11: PPO-Lagrangian in the simulator

**Status: done, negative result** (commit 0c27859) · Report: [reports/STAGE_11_REPORT.md](../../reports/STAGE_11_REPORT.md)

## Why this stage is needed

Behaviour cloning copies the oracle but cannot reason about trade-offs it never saw, and it optimises
imitation, not F1. Constrained reinforcement learning optimises what the thesis actually cares about:
**maximise F1 while keeping average spend at or below β x B_0**. The Lagrangian method raises a penalty λ
automatically when the policy overspends. The plan expected this to improve on BC.

## Purpose

- Register the cache simulator as an OmniSafe environment: reward = F1 at the last step, cost = c_t / B_0 per step, so the cost limit is directly β.
- Use OmniSafe's own PPOLag (no hand-written PPO), with the Stage 9 network as the actor and its value heads as critics, starting from each seed's BC weights.
- β = 0.8, about 5 million episodes per seed, seeds 0–4; validation every 50 epochs, keep the best-AUC checkpoint.

## What was expected (done-when)

Validation AUC is at least the BC policy's on every seed, and average spend sits at or below β.

## What was done and the outcome

**The done-when is not met; this is recorded as a negative result.**

- Five PPOLag runs reach validation **AUC 0.434 ± 0.002** against BC's **0.436 ± 0.003** (-0.005 to +0.003 per seed).
- Meanwhile AUC on the *training* questions rises on every seed: the policy **memorises the deterministic cache**. Each question gives the same outcome on every visit and the features identify the question, so ~1,000 episodes per training question teach it those questions rather than a rule that transfers.
- Spend stays near 0.5 x B_0, so λ stays 0 and β has no effect.
- BC is carried forward as the controller for the later stages; the PPO checkpoints are kept for comparison.

## Departures from the plan

- **OmniSafe adapter**: OmniSafe 0.5 handles only continuous (Box) action spaces, so actions are one-hot vectors whose argmax the environment takes, and the 5-bit mask is appended to the observation (89 dims) and applied by the actor before sampling. The algorithm is unchanged.
- **Training only the policy heads** (BC trunk frozen), actor lr 3e-4, 1,400 epochs of ~3,600 episodes: eight diagnostics showed training the whole network (with the plan's settings and several variants) always lowered validation AUC below BC.
- **β tuning is moot** because the cost constraint never binds.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/controller/omnisafe_env.py` | The simulator as an OmniSafe environment |
| `src/budgetrag/controller/ppo_lag.py` | PPOLag with the masked network as actor |
| `scripts/s11_ppo.py` | Tuning, 5 seeds, validation, report |
| `tests/test_ppo_lag.py` | Environment, adapter and a short run |

## Feeds into

Stage 12 starts from the BC checkpoints instead of these; the memorisation finding shapes how Stage 12 and the thesis discussion are framed.
