# Stage 10 report: behaviour cloning

## Data

- Labels: Stage 7 masked-oracle paths, 5,000 train-pool questions x 20 budgets B_0 ~ U[0.5, 12] x c_ref (seed 42) = 100,000 episodes.
- Set labels (`bc.labels: sets`): every within-budget path that the mask allows and that reaches the best F1 counts, not only the oracle's cheapest one. The 21,502 episodes whose best F1 is 0 carry no signal (every action is equally good) and are left out, so 78,498 episodes give 744,862 (observation, mask, optimal-action set) states (9.49 per episode, every node on an optimal path; mean set size 2.62), 84 features. Share of states where each action is optimal: RETRIEVE(3) 45.0%, RETRIEVE(5) 44.4%, ANSWER(S) 40.4%, ANSWER(M) 67.1%, ANSWER(L) 65.4%.
- Mean label F1 0.702.

## Training

- ControllerNet (90,889 parameters), loss -log P(optimal set), dropout 0.3 in the trunk, Adam lr 0.0003, batch 1024, up to 20 epochs (stopping after 5 without a better validation AUC), gradient clipping 1.0, seeds [0, 1, 2, 3, 4], on CPU.
- Validation after every epoch: greedy episodes on `val` (500 questions) at the 6 test budgets; the best-AUC epoch is kept. Best epochs: [2, 2, 8, 13, 1].
- AUC: area under F1 vs log2(B_0 / c_ref) over the test budgets, divided by the axis width (a budget-weighted mean F1; budgetrag.eval.curves).

## Validation

| Method | F1 @ 0.5 | F1 @ 1 | F1 @ 2 | F1 @ 4 | F1 @ 8 | F1 @ 12 | AUC |
|---|---|---|---|---|---|---|---|
| BC (mean of 5 seeds) | 0.278 | 0.269 | 0.498 | 0.508 | 0.538 | 0.535 | **0.436 ± 0.003** |
| Oracle | 0.340 | 0.557 | 0.686 | 0.723 | 0.748 | 0.748 | 0.643 |
| Masked oracle (the labels) | 0.325 | 0.358 | 0.663 | 0.720 | 0.748 | 0.748 | 0.592 |
| Best fixed: B2 1-step K=3 L | 0.000 | 0.000 | 0.506 | 0.506 | 0.506 | 0.506 | 0.340 |
| Best of B1-B3 at each budget | 0.277 | 0.350 | 0.506 | 0.519 | 0.554 | 0.554 | 0.461 |

Against the best of B1-B3 chosen separately at each budget (an envelope no single strategy reaches) BC's AUC is 0.436 vs 0.461; BC is above it at budgets [0.5]. The fixed strategies are scored on real cost only, with no action mask, while BC must obey the 95th-percentile mask (at B_0 = 1 the masked oracle itself only reaches 0.358).

BC mean cost per budget (in c_ref): 0.5: 0.25, 1: 0.35, 2: 1.28, 4: 2.78, 8: 4.17, 12: 4.50.

Per seed:

| Seed | Best epoch | AUC | Optimal-set acc. | Action acc. | First-step acc. | Stop/continue acc. | Over budget |
|---|---|---|---|---|---|---|---|
| 0 | 2 | 0.4348 | 0.854 | 0.288 | 0.366 | 0.591 | 0.27% |
| 1 | 2 | 0.4376 | 0.859 | 0.315 | 0.400 | 0.588 | 0.30% |
| 2 | 8 | 0.4354 | 0.854 | 0.302 | 0.381 | 0.598 | 0.23% |
| 3 | 13 | 0.4388 | 0.864 | 0.278 | 0.345 | 0.606 | 0.30% |
| 4 | 1 | 0.4316 | 0.862 | 0.309 | 0.400 | 0.583 | 0.33% |

Optimal-set accuracy: the greedy action is one of the optimal actions, over every state on an optimal path for every validation question at each test budget (14,584 states). Action accuracy is the plan's check: the greedy action equals the cheapest oracle's, on that oracle's own path (3,217 states); it is low because the oracle's choice among equally good actions depends on outcomes the policy cannot see.
Over budget: share of greedy episodes whose real cost exceeds B_0. The mask uses 95th-percentile cost estimates, so this can be above 0; the masked oracle itself is over budget on 0.00% of these episodes.

All B1-B3 strategies (F1 = 0 when the path costs more than B_0):

| Id | Strategy | F1 @ 0.5 | F1 @ 1 | F1 @ 2 | F1 @ 4 | F1 @ 8 | F1 @ 12 | AUC |
|---|---|---|---|---|---|---|---|---|
| B2 | 1-step K=3 L | 0.000 | 0.000 | 0.506 | 0.506 | 0.506 | 0.506 | 0.340 |
| B2 | 1-step K=3 M | 0.000 | 0.069 | 0.472 | 0.472 | 0.472 | 0.472 | 0.332 |
| B2 | 1-step K=5 L | 0.000 | 0.000 | 0.442 | 0.519 | 0.519 | 0.519 | 0.332 |
| B2 | 1-step K=5 M | 0.000 | 0.000 | 0.481 | 0.481 | 0.481 | 0.481 | 0.324 |
| B2 | 1-step K=3 S | 0.000 | 0.350 | 0.358 | 0.358 | 0.358 | 0.358 | 0.317 |
| B2 | 1-step K=5 S | 0.000 | 0.307 | 0.362 | 0.362 | 0.362 | 0.362 | 0.310 |
| B1 | no retrieval L | 0.277 | 0.286 | 0.287 | 0.287 | 0.287 | 0.287 | 0.286 |
| B1 | no retrieval M | 0.230 | 0.230 | 0.230 | 0.230 | 0.230 | 0.230 | 0.230 |
| B3 | 3-step K=3 M | 0.000 | 0.000 | 0.000 | 0.435 | 0.508 | 0.508 | 0.215 |
| B3 | 3-step K=3 S | 0.000 | 0.000 | 0.000 | 0.331 | 0.332 | 0.332 | 0.151 |
| B3 | 3-step K=5 L | 0.000 | 0.000 | 0.000 | 0.000 | 0.554 | 0.554 | 0.131 |
| B3 | 3-step K=3 L | 0.000 | 0.000 | 0.000 | 0.000 | 0.544 | 0.544 | 0.129 |
| B3 | 3-step K=5 S | 0.000 | 0.000 | 0.000 | 0.239 | 0.294 | 0.294 | 0.122 |
| B3 | 3-step K=5 M | 0.000 | 0.000 | 0.000 | 0.008 | 0.496 | 0.496 | 0.119 |
| B1 | no retrieval S | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |

## Label and loss choice (seed 0, exploratory)

Exploratory runs on seed 0 before fixing the Stage 10 recipe: validation AUC of the best epoch (greedy, val split, 6 test budgets). Same network, Adam lr 3e-4, batch 1024, clipping 1.0. Reproduce with scripts/s10_bc.py and the bc.* config keys (the 'oracle without F1 = 0 episodes' row filtered the replayed oracle tuples by hand).

| Labels | Loss | Dropout | Weight decay | Epochs | Best epoch | Val AUC |
|---|---|---|---|---|---|---|
| oracle (plan recipe) | cross-entropy | 0.0 | 0.0 | 20 | 5 | 0.287 |
| oracle without F1 = 0 episodes | cross-entropy | 0.0 | 0.0 | 20 | 5 | 0.358 |
| sets | -log P(set) | 0.0 | 0.0 | 20 | 1 | 0.429 |
| sets | -log P(set) | 0.3 | 0.0 | 10 | 3 | 0.435 |
| sets | -log P(set) | 0.3 | 0.1 | 10 | 3 | 0.435 |
| sets | -log P(set) (lr 0.0001) | 0.0 | 0.0 | 10 | 2 | 0.433 |
| sets | uniform soft target | 0.3 | 0.0 | 8 | 2 | 0.432 |
| sets | uniform soft target | 0.0 | 0.0 | 8 | 1 | 0.408 |

## Done-when checks

- [x] BC AUC above the best fixed strategy (B1-B3) on every seed
- [x] BC AUC below the oracle on every seed
- [x] five checkpoints saved

Outputs: reports/stage10/ (summary.json, learning_curves.csv, bc_train.json, bc_seed{0..4}.pt); the replayed dataset is data/stage10/bc_train.npz (not in git).
