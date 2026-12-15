# Stages at a glance

The thesis project is built in 17 stages. Each folder here holds one stage's documentation (`README.md`:
why the stage is needed, its purpose, what was expected, what happened) and a `code/` folder with copies of
the files that stage introduced. Each code copy starts with a comment block that says which stage it belongs to and what it does there.

**The copies are for reading.** The code that runs lives in `src/`, `scripts/`, `kaggle/`, `configs/` and
`tests/`; edit it there and refresh the copies with:

```
python stage/build_stage_folders.py
```

A file appears in the stage that created it. Files that later stages changed (for example `configs/config.yaml`
and `src/budgetrag/env/sim.py`) show their current version in their first stage.

| Stage | Title | Status | Headline result |
|---|---|---|---|
| [0](stage%200/README.md) | Project and environment setup | done | Workstation + Kaggle 2x T4; lite profile |
| [1](stage%201/README.md) | Data and frozen splits | done | 9,125 questions in 10 disjoint splits |
| [2](stage%202/README.md) | Retrieval and retrieval cache | done | Search-R1's E5 index, exact CPU search |
| [3](stage%203/README.md) | Model serving, prompts, scoring | done | All tiers answer; 99.5–100% deterministic |
| [4](stage%204/README.md) | Pilot and tier-gap gate | done | Gate passes with S = 0.5B (+11.4 / +3.5 F1) |
| [5](stage%205/README.md) | Cost model and budgets | done | c_ref = 45.7 micro-USD, measured T4 prices |
| [6](stage%206/README.md) | Outcome cache | done | 388,125 rows, 40.9 GPU-h |
| [7](stage%207/README.md) | Simulator, oracle, faithfulness gate | done | 1.75M steps/s; 99.2% match with live |
| [8](stage%208/README.md) | Features and complexity classifier | done | 84-dim observation; cache = live |
| [9](stage%209/README.md) | Controller network | done | 90,889 parameters, 9 tests pass |
| [10](stage%2010/README.md) | Behaviour cloning | done | AUC 0.436 vs best fixed 0.340 |
| [11](stage%2011/README.md) | PPO-Lagrangian | negative result | 0.434: memorises the cache |
| [12](stage%2012/README.md) | Live fine-tuning | done | Final AUC 0.437 ± 0.002 |
| [13](stage%2013/README.md) | Baselines | done | Ties best heuristics; Search-R1 reproduced |
| [14](stage%2014/README.md) | Evaluation runs | done | Test AUC 0.347 vs best baseline 0.359; no query embedding 0.364 |
| [15](stage%2015/README.md) | Statistics, figures, tables | done | Bootstrap + Holm; H1-H5 answered; 7 tables, 5 figures |
| [16](stage%2016/README.md) | Release and thesis | done, review pending | Fresh clone reproduces NQ 2x c_ref seed 0 exactly; thesis draft |
| [17](stage%2017/README.md) | Post-freeze improvement | done (after freeze) | No query embedding: test AUC 0.364 > best baseline 0.359 |
| [18](stage%2018/README.md) | Value-model controller | negative result (after freeze) | Val 0.445 < 0.449, not adopted; test 0.366, level with Stage 17 |
| [19](stage%2019/README.md) | Twice the training data | done, adopted (after freeze) | 10k training questions: val 0.451 > 0.449, adopted; test 0.366 vs Stage 17 0.364, B5 0.359 |

Full reports: `reports/STAGE_N_REPORT.md`. Plan: the project plan doc.
