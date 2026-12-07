# Stage 3: Model serving, prompts and scoring

**Status: done** (commit 252e38f / 77a7ce6) · Report: [reports/STAGE_3_REPORT.md](../../reports/STAGE_3_REPORT.md)

## Why this stage is needed

The controller chooses which language model (tier S, M or L) answers. To compare those choices fairly,
every model must be called the same way, with the same prompts, deterministic decoding, and the same
answer scoring; and every call must log its token counts, because tokens are what cost is computed
from in Stage 5. Scoring code is imported from prior work so EM/F1 numbers are comparable with published results.

## Purpose

- One call to generate text with any tier: `generate(tier, prompts, ...)` returning text, input/output token counts and mean log-probability.
- Four versioned prompt templates: answer (with passages), closed-book answer, tentative answer (AutoSearch style) and sub-query.
- Answer extraction plus EM/F1 reused from Search-R1 / FlashRAG.
- A determinism check: the same prompt twice should give the same answer.

## What was expected (done-when)

All three tiers answer the validation questions with top-3 passages without errors, and token counts are logged for every call.

## What was done and the outcome

- 2,000 calls per tier on the 500 validation questions (answer, closed-book, tentative, sub-query), generated on Kaggle and scored on the workstation. Every call has token counts. **Pass.**
- F1 with top-3 passages: S (1.5B) 44.8, M (3B) 47.0, L (7B) 50.6. Retrieval helps a lot: closed-book F1 is only 18.7 / 23.0 / 28.7.
- Determinism: 99.5% (S), 100% (M), 100% (L) identical outputs on 200 repeated prompts.
- Small models often write sub-queries that just repeat the question (S 21%, M 18%, L 3%).
- The gap between S and M (+2.2 F1) was already below the 3-point gate Stage 4 would apply, an early warning that S had to change.

## Departures from the plan

- **vLLM offline engine instead of one HTTP server per tier**: Kaggle has no long-lived servers, so prompts are written to job files, run in a batch on Kaggle, and the outputs are scored locally.
- **float16 instead of bfloat16**: T4 GPUs do not support bfloat16.
- Tiers here are the lite ones (1.5B / 3B / 7B); Stage 4 later replaced S with 0.5B.

## Files in `code/`

| File | Role |
|---|---|
| `configs/prompts/v1/*.txt` | The four prompt templates |
| `src/budgetrag/llm/prompts.py`, `llm/client.py` | Prompt rendering and the vLLM wrapper |
| `src/budgetrag/eval/answers.py`, `eval/metrics.py` | Answer extraction and reused EM/F1 |
| `scripts/s03_build_prompts.py`, `scripts/s03_score.py` | Workstation side: build jobs, score outputs |
| `kaggle/stage3_generate.py`, `run_stage3.sh`, `stage3.ipynb`, `make_stage3_notebook.py` | Kaggle side |
| `tests/test_llm.py` | Extraction edge cases, metrics, prompts, the wrapper |

## Feeds into

Every later LLM call (Stages 4, 6, 7, 12, 13) uses this client, these prompts and this scoring.
