# Stage 11 report: PPO-Lagrangian in the simulator

## Setup

- OmniSafe 0.5 `PPOLag` with its rollout, GAE, clipped loss, critic and Lagrange updates; the simulator is registered as an OmniSafe environment (`controller/omnisafe_env.py`), reward = F1 at the answer, cost = c_t / B_0 per step, so an episode's cost is the share of its budget spent and the cost limit is beta.
- Policy adapter (`controller/ppo_lag.py`): the BC ControllerNet of the same seed is the actor; the 5-bit mask travels in the observation and is applied before sampling; actions are one-hot (OmniSafe handles only Box spaces). The reward and cost critics are copies of the BC network read through its value heads.
- The actor updates only its policy heads (stop, K, tier; the BC trunk stays fixed). beta 0.8, actor lr 0.0003, critic lr 0.0003, 256 parallel episodes, 10,240 steps per epoch (~3,643 episodes), 1400 epochs (~5.1M episodes), 4 update passes, minibatch 512, clip 0.2, gamma 1.0, GAE lambda 0.95, entropy coefficient 0.01 -> 0.001 (linear), critic warm-up 0 epochs, B_0 ~ U[0.5, 12] x c_ref on the train pool.
- Validation every 50 epochs: greedy episodes on `val` (500 questions) at the 6 test budgets; the best-AUC epoch is kept (the BC starting point, epoch 0, is not a candidate).

## Tuning (seed 0, validation)

| Run | beta | Actor lr | Epochs reached | Best epoch | Best val AUC (BC) | Last spend / B_0 | Last lambda |
|---|---|---|---|---|---|---|---|
| tune_b0.7_lr3e-4 | 0.7 | 0.0003 | 1250 | 550 | 0.4357 (0.4348) | 0.483 | 0.000 |
| tune_b0.8_lr1e-3 | 0.8 | 0.001 | 1250 | 350 | 0.4343 (0.4348) | 0.478 | 0.000 |
| tune_b0.8_lr3e-4 | 0.8 | 0.0003 | 1250 | 550 | 0.4357 (0.4348) | 0.483 | 0.000 |
| tune_b0.9_lr3e-4 | 0.9 | 0.0003 | 1250 | 550 | 0.4357 (0.4348) | 0.483 | 0.000 |

These full-length runs (policy heads only, entropy 0.01 -> 0.001 over 1,400 epochs) were stopped at the epoch shown when the session running them ended; every validation up to then is in the logs. The three beta values give identical runs: average spend stays near half the budget, far below every beta, so the multiplier stays at 0 and the constraint never acts. Chosen: actor lr 0.0003 (beta 0.8, the plan's value, since beta has no effect).

## Diagnostics (seed 0, 150 epochs, validation every 10)

| Run | Change | Best epoch | Best val AUC (BC 0.4348) | Val AUC at 150 |
|---|---|---|---|---|
| diag_A | whole network, lr 1e-4 (plan settings) | 70 | 0.4338 | 0.4259 |
| diag_B_warm20 | whole network, lr 1e-4, 20-epoch critic warm-up | 10 | 0.4348 | 0.4308 |
| diag_C_lr3e-5 | whole network, lr 3e-5 | 80 | 0.4350 | 0.4344 |
| diag_D_ent0 | whole network, lr 1e-4, no entropy bonus | 90 | 0.4348 | 0.4296 |
| diag_E_heads | policy heads only, lr 1e-4 | 140 | 0.4348 | 0.4322 |
| diag_F_heads_lr3e-4 | policy heads only, lr 3e-4 | 150 | 0.4377 | 0.4377 |
| diag_G_noise0.5 | whole network, lr 1e-4, feature noise 0.5 | 70 | 0.4342 | 0.4261 |
| diag_H_noise1 | whole network, lr 1e-4, feature noise 1.0 | 40 | 0.4264 | 0.4194 |

In these short runs the entropy coefficient falls 0.01 -> 0.001 over 150 epochs instead of 1,400.

## Validation

| Method | F1 @ 0.5 | F1 @ 1 | F1 @ 2 | F1 @ 4 | F1 @ 8 | F1 @ 12 | AUC |
|---|---|---|---|---|---|---|---|
| PPO-Lagrangian (5 seeds) | 0.281 | 0.285 | 0.484 | 0.512 | 0.525 | 0.523 | **0.434 ± 0.002** |
| BC (Stage 10) | 0.278 | 0.269 | 0.498 | 0.508 | 0.538 | 0.535 | 0.436 ± 0.003 |
| Oracle | 0.340 | 0.557 | 0.686 | 0.723 | 0.748 | 0.748 | 0.643 |
| Masked oracle | 0.325 | 0.358 | 0.663 | 0.720 | 0.748 | 0.748 | 0.592 |
| Best fixed: B2 1-step K=3 L | 0.000 | 0.000 | 0.506 | 0.506 | 0.506 | 0.506 | 0.340 |
| Best of B1-B3 at each budget | 0.277 | 0.350 | 0.506 | 0.519 | 0.554 | 0.554 | 0.461 |

PPO mean cost per budget (in c_ref): 0.5: 0.27, 1: 0.34, 2: 1.28, 4: 2.31, 8: 3.82, 12: 4.42.

| Seed | Best epoch | BC AUC | PPO AUC | Gain | Train spend / B_0 | lambda | Val spend / B_0 | Over budget | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1350 | 0.4348 | 0.4377 | +0.0029 | 0.494 | 0.000 | 0.475 | 0.37% | 230 |
| 1 | 100 | 0.4376 | 0.4351 | -0.0025 | 0.507 | 0.000 | 0.505 | 0.37% | 230 |
| 2 | 50 | 0.4354 | 0.4317 | -0.0037 | 0.478 | 0.000 | 0.493 | 0.33% | 230 |
| 3 | 150 | 0.4388 | 0.4335 | -0.0053 | 0.468 | 0.000 | 0.474 | 0.43% | 231 |
| 4 | 150 | 0.4316 | 0.4333 | +0.0017 | 0.498 | 0.000 | 0.500 | 0.37% | 230 |

Train spend / B_0 and lambda: means over the last 10% of epochs (the quantity the Lagrangian constrains). Val spend / B_0: the greedy policy's mean cost / B_0 averaged over the test budgets. Over budget: share of greedy validation episodes whose real cost exceeds B_0 (the mask uses 95th-percentile cost estimates).

## Memorisation check

Greedy AUC at the test budgets on the 5,000 training questions vs the validation questions:

| Seed | BC train | PPO train | BC val | PPO val |
|---|---|---|---|---|
| 0 | 0.4623 | 0.4885 | 0.4348 | 0.4377 |
| 1 | 0.4616 | 0.4746 | 0.4376 | 0.4351 |
| 2 | 0.4844 | 0.4918 | 0.4354 | 0.4317 |
| 3 | 0.4998 | 0.5110 | 0.4388 | 0.4335 |
| 4 | 0.4508 | 0.4663 | 0.4316 | 0.4333 |

The cache gives every question the same outcome on every visit, and the 82 features identify the question, so on-policy RL over ~1,000 episodes per training question learns which action pays off for each training question rather than a rule that transfers.

## Done-when checks

- [ ] PPO validation AUC >= BC's on every seed
- [x] average training spend (share of B_0, last 10% of epochs) <= beta = 0.8 on every seed
- [x] five checkpoints saved

## Outcome: negative result

PPO-Lagrangian does not improve on behaviour cloning out of sample: the validation AUC changes by -0.0053 to +0.0029 across seeds (mean -0.0014), within seed noise, while the training-question AUC rises on every seed. The budget constraint never binds (spend ~half of B_0, lambda = 0), so beta has no effect. The BC controller (Stage 10) is carried forward as the controller for the later stages; the PPO checkpoints are kept for comparison.

Outputs: reports/stage11/ (summary.json, training_curves.csv, ppo_seed{0..4}.pt); OmniSafe logs and all runs in data/stage11/ (not in git).
