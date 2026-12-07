# Stage 10: Behaviour cloning

**Status: done** (commit 0d4e438) · Report: [reports/STAGE_10_REPORT.md](../../reports/STAGE_10_REPORT.md)

## Why this stage is needed

Reinforcement learning from a random start wastes most of its episodes learning obvious things (for
example, that answering with the 0.5B model without evidence is usually wrong). Imitating the oracle first
gives a sensible warm-start policy, so RL in Stage 11 only has to refine it. The behaviour-cloned policy is
also a result in its own right: the "BC only" ablation.

## Purpose

- Dataset: for each training-pool question, 20 budgets drawn from U[0.5, 12] x c_ref (seed 42); one (observation, mask, target) example per step of an oracle path.
- Train the Stage 9 network with Adam, batch 1,024, gradient clipping 1.0, seeds 0–4.
- Validate every epoch by running the policy greedily in the simulator on validation at the six test budgets; keep the best epoch by AUC of the F1–cost curve.

## What was expected (done-when)

Validation AUC is clearly above the best fixed strategy (B1–B3) and below the oracle.

## What was done and the outcome

- Five BC checkpoints reach validation **AUC 0.436 ± 0.003**, against **0.340** for the best fixed strategy (B2: one top-3 retrieval, then L) and **0.643** for the oracle. **Pass.**
- 744,862 training states from 5,000 questions x 20 budgets.
- The policy never breaks the budget more than the mask allows.

## Departures from the plan

- **Set-valued labels instead of the oracle's single path.** The plan's recipe (copy the oracle's one cheapest
  path, cross-entropy) learned to answer early with S, because whether the 0.5B model happens to be right is
  something the policy cannot see. It reached only 0.287 AUC, below the fixed baseline. Instead, every
  within-budget path that reaches the best F1 counts, each state's target is the *set* of actions that stay on such a
  path, and the loss is -log P(set). That reached 0.435 on seed 0. Episodes whose best F1 is 0 (21.5%) give no states.
- **Dropout 0.3 and early stopping** (5 epochs without improvement): with 5,000 questions the network memorises the training set within 3 epochs. Best epochs were 1–13. Trained on CPU.
- **AUC definition** (used from here on): F1 against log2(B_0 / c_ref) at the six test budgets, trapezoid area divided by the axis width, so it reads as a budget-weighted mean F1 on a 0–1 scale.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/controller/bc.py` | Set labels, the loss, training loop with early stopping |
| `src/budgetrag/eval/curves.py` | F1–cost curves, AUC, fixed baselines B1–B3 |
| `scripts/s10_bc.py` | Builds the data, trains 5 seeds, evaluates, writes the report |
| `tests/test_bc.py` | Data, labels, loss, evaluation, AUC |

## Feeds into

The BC checkpoints are Stage 11's starting point and, after Stage 11 failed to improve them, Stage 12's starting point too.
