# Stage 16 report: packaging, release and thesis

Stage 16 makes the repository rerunnable from a fresh clone, states what the licences allow to be released,
and writes the thesis draft from the stage reports. Done when a fresh clone reproduces one main-table cell
and the supervisor has reviewed the draft: the first part passes; the review is pending.

## Reproduction from a fresh clone

`python scripts/s16_reproduce.py` loads the released seed-0 checkpoint (`reports/stage12/final_seed0.pt`), runs
it greedily on every question of the NQ test set at budget 2 x c_ref, and compares with the Stage 15 table row
(`reports/stage15/data/seeds.parquet`, method "Ours (Stage 12 final)").

| Dataset | Budget | Seed | Questions | F1 | Table F1 | Cost (c_ref) | Table cost | Reproduced |
|---|---|---|---|---|---|---|---|---|
| NQ | 2 x c_ref | 0 | 500 | 0.475106 | 0.475106 | 1.285898 | 1.285898 | **yes** (exit code 0) |

Run on a fresh clone of `main` (in a scratch folder, nothing copied from the working tree except the outcome
cache, pointed to with `cache.out=...`), and again on the working tree: identical to every printed digit. On
the same fresh clone `python scripts/s15_stats.py all` rebuilt every table and figure; the tables were
identical to the committed ones.

## What is released

| Artefact | Where | Released |
|---|---|---|
| Code, configs, prompts | `src/`, `scripts/`, `configs/` | yes (repository) |
| Price tables | `configs/prices/` | yes |
| Controller checkpoints, 5 seeds | `reports/stage12/final_seed{0-4}.pt` | yes |
| Mask table, c_ref, feature scaler | `reports/stage6/mask_costs.json`, `reports/stage5/budgets.json`, `reports/stage16/scaler.json` | yes |
| Per-question evaluation data | `reports/stage15/data/` (compact form of the Stage 14 rows) | yes |
| Tables, figures, hypothesis paragraphs | `reports/stage15/tables/`, `reports/stage15/figures/` | yes (rebuilt by `s15_stats.py all`) |
| Outcome cache (388,125 answers) | `data/cache/` | **no**: rebuilt with `scripts/s06_cache.py` |

The cache is not released because it consists of model outputs on licensed questions: answers by
Qwen2.5-3B (Qwen Research License, non-commercial; derived works must say "Built with Qwen") on FlashRAG
questions (CC BY-SA 4.0), and the Search-R1 corpus and checkpoints state no licence. `THIRD_PARTY.md`
lists every model, dataset and reused repository with its licence. The README's "Reproducing the thesis"
section gives one command per stage with its run time.

## Thesis draft

`thesis/thesis.tex` (report class; `tectonic -X compile thesis.tex`, or Overleaf with `reports/` and
`configs/` next to `thesis/`), 35 pages:

| Chapter | Built from |
|---|---|
| 1 Introduction, 2 Literature review | Plan, Stage 4 pilot (depth x model interaction) |
| 3 Methodology | Stages 4-12: formulation, cache, cost model, mask, features, BC, PPO-Lagrangian, live fine-tuning |
| 4 Experimental setup | Stages 1-3, 13-14: hardware, splits, retrieval, tier gate, baselines, metrics, protocol |
| 5 Results | Stage 15 tables, figures and hypothesis paragraphs, `\input` from `reports/stage15/` (no number typed by hand) |
| 6 Threats to validity | The plan's risk register with what actually happened |
| 7 Conclusion | |
| Appendices | Hyperparameters, the four prompts (read from `configs/prompts/v1/`), stage commits, reproduction |

Numbers typed in the text (outside the generated tables) were checked against the stage reports; five
sentences were corrected in the process (the strongest non-oracle method is B9 with tier L, 0.366; random
actions are below the full controller, not below every learned variant; Search-R1 7B agents cost 9.8-10.8
c_ref; reproduced Search-R1 EM is within eight points of the published values; re-pricing changes the ranking
little, the fixed three-step baseline moving most).

Stage 15 change made for the thesis: `s15_stats.py report` now also writes `tables/hypotheses.tex`, and a
bug that dropped every data row from `main_auc.tex` (a NaN rule flag read as true) is fixed.

An IEEE-format paper draft is in `paper/`.

## Done when

- A fresh clone reproduces one main-table cell: **yes**.
- The supervisor has reviewed the draft: **pending** (external).
