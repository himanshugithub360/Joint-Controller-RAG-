# Stage 1: Data acquisition and frozen splits

**Status: done** (commit 2a9c8f4) · Report: [reports/STAGE_1_REPORT.md](../../reports/STAGE_1_REPORT.md)

## Why this stage is needed

A trained controller is only trustworthy if the questions it was trained on, tuned on and tested on
never overlap, and if every stage uses exactly the same questions. If splits were re-sampled per stage,
a question could leak from training into testing and inflate the results. Freezing the split ID lists
once, in git, removes that risk for the whole project.

## Purpose

- Load the seven open-domain QA benchmarks (NQ, HotpotQA, TriviaQA, PopQA, 2WikiMultiHopQA, MuSiQue,
  Bamboogle) from FlashRAG in one record format: id, question, gold answers.
- Sample disjoint splits with seed 42: a training pool, a validation set, a live fine-tuning set (Stage 12) and one test set per benchmark.
- Write the frozen ID lists to `data/splits/` and a single `data/questions.parquet`; every later stage reads questions only through them.

## What was expected (done-when)

Question counts match the dataset cards, and the overlap test passes (no ID in two splits, every test ID exists, every question has gold answers).

## What was done and the outcome

9,125 questions in 10 splits, 9,125 unique IDs (seed 42):

| Split | Questions |
|---|---|
| train_pool | 5,000 (2,500 NQ + 2,500 HotpotQA) |
| val | 500 (250 + 250) |
| live_ft | 500 (250 + 250) |
| test_* | 500 each for NQ, HotpotQA, TriviaQA, PopQA, 2WikiMultiHopQA, MuSiQue; 125 for Bamboogle |

The full test files match the dataset cards (NQ 3,610, HotpotQA 7,405, TriviaQA 11,313, PopQA 14,267,
2Wiki 12,576, MuSiQue 2,417, Bamboogle 125). MuSiQue's test sample has 274 two-hop, 156 three-hop and 70 four-hop questions.
The overlap tests pass.

## Departures from the plan

The plan's sizes (20,000 training, 1,000 validation, 2,000 live fine-tuning, the full test sets) were
cut to the sizes above to fit Kaggle's GPU budget. Confidence intervals are wider as a result.

## Files in `code/`

| File | Role |
|---|---|
| `scripts/s01_make_splits.py` | Downloads the data, samples and freezes the splits, writes `questions.parquet` |
| `src/budgetrag/data/flashrag.py` | Reads FlashRAG files into one format |
| `src/budgetrag/data/splits.py` | Disjoint, seeded sampling; reading/writing the ID lists |
| `tests/test_splits.py` | No overlap, IDs exist, answers non-empty |

## Feeds into

Stage 2 retrieves passages for every question here; Stages 6–13 train and evaluate on these exact splits.
