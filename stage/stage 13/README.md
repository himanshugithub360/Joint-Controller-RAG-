# Stage 13: Baselines

**Status: done** (commit 2305d52) · Report: [reports/STAGE_13_REPORT.md](../../reports/STAGE_13_REPORT.md)

## Why this stage is needed

A result means nothing without comparisons. To claim the learned controller is useful, it has to be
compared with simpler rules (always retrieve once, stop when confident), with published routing and
cascade methods, with our own method minus one decision, and with published RL search agents, all under
**the same retriever, prompts, scoring and cost model**, and in the same output format.

## Purpose

| ID | Baseline |
|---|---|
| B1–B3 | No retrieval / one retrieval / fixed 3 steps, each tier, best chosen per budget |
| B4 | Adaptive-RAG classifier chooses the retrieval depth |
| B5 | Confidence stop: answer once the tentative answer's log-prob passes a threshold |
| B6 | RouteLLM's matrix-factorisation router picks the tier |
| B7 | FrugalGPT cascade S -> M -> L on answer log-prob |
| B8 | B4's depth + B6's tier |
| B9 / B10 | Our training code with the tier fixed / depth fixed |
| B11 | Random actions at matched cost |
| B12–B14 | RL agents: Search-R1, AutoSearch, Router-R1 |

## What was expected (done-when)

Every baseline produces a result row (or curve) on the validation split with the same output format as our method; RL agents reproduce their published numbers closely.

## What was done and the outcome

Validation AUC (higher is better):

| Method | AUC |
|---|---|
| Oracle | 0.643 |
| B9 our code, tier fixed to L | 0.447 (but up to 4.8% of episodes over budget vs ours 1.6%) |
| **Ours (Stage 12)** | **0.437 ± 0.002** |
| B5 confidence stop / B2 one retrieval | 0.437 |
| B4 / B8 / B6 / B10 / B7 / B3 | 0.429–0.435 |
| B11 random at matched cost | 0.340 |
| B1 no retrieval | 0.286 |

- **Ours ties the best simple baselines** once they share its budget fallback rule; it is far above random and far below the oracle.
- **B12 Search-R1** (released v0.2 checkpoints, 3B/7B, PPO/GRPO; 6,000 trajectories over five Kaggle rounds): the 7B PPO agent reaches F1 0.614 when cost is ignored, but spends 9.8 x c_ref per question; under the hard budget the best agent's AUC is 0.334. Reproduction vs the paper (EM): 7B NQ 0.498 vs 0.480, HotpotQA 0.396 vs 0.433; 3B NQ 0.362 vs 0.406, HotpotQA 0.252 vs 0.284.
- **B13 AutoSearch** and **B14 Router-R1** are documented as dropped.
- These are validation numbers, where the baselines' knobs were chosen; Stage 14's test split gives the unbiased comparison.

## Departures from the plan

- **One budget fallback for every rule-based baseline**: published methods have no budget input, so when the action they want is masked, they answer now with their intended tier, else the largest affordable smaller tier. Knobs are chosen per test budget on the training pool.
- **RouteLLM** is trained with its own code, but on E5 question embeddings instead of paid OpenAI embeddings.
- **Search-R1** ran one Kaggle round per agent turn with search on the workstation in between, in float16; 3B is priced as tier M and 7B as L. The 32B checkpoint does not fit two T4s. Kaggle queue waits of up to 9 hours per round were the main cost.
- **AutoSearch** releases no checkpoint and trains on multi-A100 nodes; **Router-R1** calls paid API models.

## Files in `code/`

| File | Role |
|---|---|
| `src/budgetrag/baselines/policies.py` | B1–B8 policies and the shared fallback |
| `src/budgetrag/baselines/cascade.py` | B7 cascade |
| `src/budgetrag/baselines/routellm.py` | B6 router training and routing |
| `src/budgetrag/baselines/restrict.py` | B9/B10 restricted action masks |
| `src/budgetrag/baselines/run.py` | Common output format, per-budget knob choice |
| `scripts/s13_baselines.py` | Runs every cache baseline, trains B9/B10 |
| `scripts/s13_agents.py` | Search-R1 rounds and scoring |
| `scripts/s13_report.py` | `results.csv` and the report |
| `tests/test_baselines.py` | Baseline unit tests |

## Feeds into

Stage 14 runs these same methods on the test split.
