# Stage 5: Cost model, price table and budgets

**Status: done** (commit 71fec43) · Report: [reports/STAGE_5_REPORT.md](../../reports/STAGE_5_REPORT.md)

## Why this stage is needed

The thesis question is about answering well **under a budget**, so "cost" must be one well-defined
number that every method is charged in the same way. Without a single cost function, the controller and
the baselines could not be compared, and the budget would have no unit. This stage also fixes the budget
grid the controller is trained and tested on.

## Purpose

- A price table and one function that turns a call's input/output tokens into a cost; a retrieval price per search.
- Step and path costs: a RETRIEVE step pays for its sub-query, the search and the tentative answer; an ANSWER pays for the tier's answer.
- A reference unit, **c_ref** = the average cost of one top-3 retrieval plus one M (3B) answer.
- Budgets: training B_0 ~ U[0.5, 12] x c_ref; test grid {0.5, 1, 2, 4, 8, 12} x c_ref.
- Alternative cost views (secondary price table, GPU-seconds, FLOPs) for robustness checks.

## What was expected (done-when)

Every logged pilot call can be costed three ways, and the budget grid spans the cheapest to the most expensive path.

## What was done and the outcome

- **c_ref = 45.7 micro-USD.**
- The test grid runs from the cheapest path (0.11 x c_ref) to past the most expensive one (5.8 x c_ref on average). The 8x and 12x budgets never bind.
- Every pilot call is costed with the primary table, the secondary table and GPU-seconds.

## Departures from the plan

**Measured price table instead of a provider's list prices.** No provider still lists Qwen2.5
0.5B / 3B / 7B together, and size-band prices give S and M the same price (which would make tier choice
meaningless). The primary table is fitted from Stage 4's logs: GPU-seconds per input and output token per
model (R^2 0.88–0.96), priced at $0.35 per T4 GPU-hour (Google Cloud on-demand). Retrieval (0.254 s of CPU per
query) is priced at the same rate. Fireworks' size-band prices are kept as the secondary table.

## Files in `code/`

| File | Role |
|---|---|
| `configs/prices/primary_2026-11-29.yaml` | Measured T4 price table |
| `configs/prices/secondary.yaml` | Fireworks size-band prices |
| `src/budgetrag/cost/prices.py` | Loads a price table |
| `src/budgetrag/cost/model.py` | Cost of a call, a step and a path; c_ref; budgets |
| `scripts/s05_cost.py` | Costs the pilot, sets c_ref and the grid, writes the report |
| `tests/test_cost.py` | Additivity; price file changes only costs |

## Feeds into

Every cost in Stages 6–13 (the cache's cost columns, the action mask, rewards, baselines and Search-R1's costing).
