# Joint-Controller-RAG

Budget-constrained joint retrieval and LLM routing: a small learned controller decides, for
each question and a cost budget B₀, whether to **RETRIEVE(K)** more passages or
**ANSWER(M)** with a small, medium or large LLM. It is trained as a constrained POMDP
(behaviour cloning, then PPO-Lagrangian with an action mask) on an offline outcome cache,
then fine-tuned and evaluated live. M.Tech thesis code.

## Where things run

This project runs on one workstation plus free Kaggle GPUs.

| Machine | Hardware | Runs |
|---|---|---|
| Workstation (Windows) | Quadro P4000 8 GB, Xeon 16 threads, 64 GB RAM, ~1.8 TB free | Data, BM25, features, simulator, controller training, evaluation, statistics |
| Kaggle notebook | 2× T4 16 GB, ~30 GPU-hours/week | All LLM calls (vLLM): pilots, outcome cache, live fine-tuning and evaluation |

vLLM needs compute capability ≥ 7.0, so the P4000 (6.1) cannot serve models. Kaggle's
**T4 x2** accelerator (7.5) can; its P100 option cannot.

### Scale profiles

`configs/profile/lite.yaml` (default) fits the hardware above; `full.yaml` keeps the
original plan for a later run on bigger GPUs.

| | lite | full |
|---|---|---|
| Model tiers S / M / L | Qwen2.5 0.5B / 3B / 7B Instruct (float16); helper 1.5B (S was 1.5B until the Stage 4 gate) | Qwen2.5 3B / 7B / 32B Instruct (bfloat16) |
| Training pool | 5,000 (2,500 NQ + 2,500 HotpotQA) | 20,000 |
| Validation / live fine-tuning | 500 / 500 | 1,000 / 2,000 |
| Test | 500 per dataset (Bamboogle 125) ≈ 3,125 | all test splits ≈ 51,700 |
| Primary retriever | E5 over 21M passages, exact search on CPU (Search-R1's index) | E5 + FAISS over 21M passages |

Lite results are not directly comparable with Search-R1's published tables; the full
profile is kept so they can be.

## Setup

Local (Anaconda is at `D:\anaconda3` on the workstation):

```powershell
conda env create -f envs/local.yml
conda activate budgetrag
pip install -e .
python scripts/s00_check_env.py --label local
python scripts/s00_fetch_third_party.py
pytest
```

Kaggle: upload `kaggle/stage0_smoke.ipynb`, set Accelerator to **GPU T4 x2** and Internet
on, add a `GITHUB_TOKEN` secret if this repo is private, then run all cells.

## Layout

```
configs/              Hydra config, scale profiles, versioned prompt templates (configs/prompts/v1)
envs/                 local conda env, Kaggle pip requirements
src/budgetrag/        thesis code: data, retrieval, llm, cache, cost, env, features, controller, baselines, eval
scripts/sNN_*.py      one entry script per stage
kaggle/               notebooks and scripts that run on Kaggle GPUs
tests/                pytest unit tests
data/splits/          frozen split ID lists (committed); everything else in data/ is rebuilt
reports/              STAGE_N reports (thesis appendix material)
third_party/          reused repos at pinned commits (fetched, not committed; see THIRD_PARTY.md)
```

## Reproducing the thesis

One command (or one round loop) per stage. Times are from this run's own logs on the hardware above;
"Kaggle" steps run on a T4 x2 notebook (`bash kaggle/run_stage6.sh <round> "<shards>"`, job files published
with `bash scripts/publish_jobs.sh <round>`), everything else on the workstation.

| Stage | Command(s) | Where | Time |
|---|---|---|---|
| 0 | `python scripts/s00_check_env.py --label local`; `python scripts/s00_fetch_third_party.py`; `pytest` | both | ~30 min setup; Kaggle smoke test ~10 min |
| 1 | `python scripts/s01_make_splits.py` | workstation | < 1 min (after the FlashRAG download) |
| 2 | `python third_party/Search-R1/scripts/download.py --save_path data/wiki18`; `python scripts/s02_build_retrieval_cache.py` | workstation | download (60 GB) + 39 min retrieval pass |
| 3 | `python scripts/s03_build_prompts.py`; Kaggle `kaggle/stage3.ipynb`; `python scripts/s03_score.py` | both | ~25 min on Kaggle |
| 4 | `python scripts/s04_pilot.py round 1..3` (Kaggle between rounds); `... report` | both | 2.8 GPU-h + 17 min retrieval |
| 5 | `python scripts/s05_cost.py fit`; `... report` | workstation | < 1 min |
| 6 | `python scripts/s06_cache.py round 1..3` (Kaggle between rounds); `... build` | both | 40.9 GPU-h (two Kaggle weeks) + 79 min retrieval |
| 7 | `python scripts/s07_sim.py oracle`; `python scripts/s07_gate.py plan / round 1..3 / compare`; `python scripts/s07_sim.py report` | both | minutes + 0.6 GPU-h gate |
| 8 | `python scripts/s08_features.py export`; Kaggle `bash kaggle/run_stage8.sh`; `... classifier / embed / build / check` | both | 2.3 GPU-h classifier; features 50 s |
| 9 | `pytest tests/test_controller.py` | workstation | seconds |
| 10 | `python scripts/s10_bc.py data`; `... train`; `... report` | workstation | ~90 s per seed |
| 11 | `python scripts/s11_ppo.py run --seed=<s> --tag=final`; `... report` | workstation | ~3.8 h per seed (CPU, five in parallel) |
| 12 | `python scripts/s12_live.py round 1..3` (Kaggle); `... build`; `... finetune --seed=<s>`; `... report` | both | 3.2 GPU-h + minutes |
| 13 | `python scripts/s13_baselines.py cache`; `... ours --variant=<v> --seed=<s>`; `python scripts/s13_agents.py round 1..5` (Kaggle); `... finish`; `python scripts/s13_baselines.py report` | both | 4 min cache baselines; ~2 min per B9/B10 run; 2.1 GPU-h agents |
| 14 | `python scripts/s14_eval.py train --variant=<v> --seed=<s>` (70 runs); `... ppo --variant=<v> --seed=<s>` (10 runs); `... freeze`; `... test --group=main/variants/ppo/recost`; `... traces`; `... report` | workstation (+ Kaggle for B12) | ~2-4 min per BC variant; ~3.8 h per PPO variant; ~3 min per test group |
| 15 | `python scripts/s15_stats.py data`; `python scripts/s15_stats.py all` (or `make all`) | workstation | ~2 min + ~3 min |
| 16 | `python scripts/s16_reproduce.py cache.out=<rebuilt cache>` | workstation | < 1 min |
| 17 (post-freeze) | `python scripts/s17_improve.py train --seed=<5..9>`; `... tune`; `... freeze`; `... test` | workstation | ~12 min + ~10 min + < 1 min + ~3 min |
| 18 (post-freeze) | `python scripts/s18_value.py train --seed=<0..4>`; `... tune`; `... freeze`; `... test` | workstation | ~3 min + ~15 min + < 1 min + ~3 min |
| 19 (post-freeze) | `python scripts/s19_data.py prepare`; `... round 1`; `bash kaggle/stage19/drive.sh 1` (rounds 1-3 on Kaggle + build); `python scripts/s19_train.py data`; `... train --seed=<10..14>`; `... tune`; `... freeze`; `... test` | both | ~25 min + 30.8 GPU-h (3 rounds) + ~20 min CPU |

The final check of Stage 16 reproduces one main-table cell (NQ, budget 2 x c_ref, seed 0) from the released
checkpoint; everything it needs is in the repository except the outcome cache, which is not released (see
[THIRD_PARTY.md](THIRD_PARTY.md)) and is rebuilt by Stage 6.

**Licences.** The controller checkpoints were trained on outputs of Qwen2.5 models, including Qwen2.5-3B under
the Qwen Research License: **Built with Qwen**, for non-commercial research use. Datasets and the other models
are listed with their licences in [THIRD_PARTY.md](THIRD_PARTY.md).

## Stages

| Stage | What | Status |
|---|---|---|
| 0 | Environments, pinned third-party code, smoke tests | Done: local and Kaggle pass, all three tiers answer (`reports/STAGE_0_REPORT.md`) |
| 1 | Datasets and frozen splits | Done, lite profile: 9,125 questions (`reports/STAGE_1_REPORT.md`) |
| 2 | Retrieval (BM25, E5) and retrieval cache | E5 done: top-10 for all 9,125 questions (`reports/STAGE_2_REPORT.md`); BM25 pending (only for E6) |
| 3 | Model serving on Kaggle, prompts, EM/F1 | Done: all three tiers answer the 500 validation questions; top-3 answer F1 1.5B 44.8 / 3B 47.0 / 7B 50.6; 99.5–100% deterministic (`reports/STAGE_3_REPORT.md`) |
| 4 | Pilot and tier-gap gate | Done: gate fails for 1.5B/3B/7B (M−S = +2.1), passes with the planned fallback S = 0.5B (+11.4, +3.5); retrieval helps on HotpotQA; K stays {3, 5}; cache projected at 48 GPU-h ≈ 29 h of Kaggle time (`reports/STAGE_4_REPORT.md`) |
| 5 | Cost model and budgets | Done: primary prices measured on Kaggle T4 (per-token GPU-seconds fit, $0.35/GPU-h), secondary = Fireworks size bands; every pilot call costed 4 ways; c_ref = 45.7 micro-USD; test grid {0.5 … 12} × c_ref spans cheapest (0.11) to most expensive path (5.8) (`reports/STAGE_5_REPORT.md`) |
| 6 | Outcome cache | Done: full depth-3 trees (15 nodes × 3 tiers) for all 8,625 cached questions (val, train pool, 7 test sets), 388,125 rows; 3 Kaggle rounds, 40.9 GPU-h (plus 2.8 reused from Stage 4); best-node F1 val S 50.5 / M 63.4 / L 66.8, any tier any node 71.0; matches the Stage 4 pilot (11 of 12 cells within question-level noise; 22,489 of 22,500 pilot rows reproduced exactly) (`reports/STAGE_6_REPORT.md`) |
| 7 | Simulator, oracle, faithfulness gate | Done: Gymnasium vector env over the cache at 1.75M steps/s (one thread); oracle and masked-oracle labels (100,000 behaviour-cloning labels, train-pool F1 0.70); faithfulness gate passes: 1,500 validation episodes replayed live (fresh E5 search, every LLM call re-run on Kaggle) give 99.20% identical answers and 0.02% cost difference (`reports/STAGE_7_REPORT.md`) |
| 8 | Features and the complexity classifier | Done: Adaptive-RAG's T5-large classifier retrained with its own script and labels (FLAN-T5-XL set), validation accuracy 53.70% (25 epochs; 2.3 Kaggle GPU-h); 84-dim observation = 64 PCA of E5 question embedding + 4 complexity + 6 evidence + 3 confidence + 5 progress (stored per cache node) + 2 budget (added by the env); cache features equal live features on all 2,702 gate nodes with matching inputs (100 of 100 sampled) (`reports/STAGE_8_REPORT.md`) |
| 9 | Controller network and action masking | Done: 84 → 256 → 256 trunk with stop / K / tier heads combined into 5 actions, mask applied after combining, reward and cost value heads; 90,889 parameters; 9 unit tests pass, forward pass of 4,096 observations 0.97 ms on a T4 (`reports/STAGE_9_REPORT.md`) |
| 10 | Behaviour cloning | Done: 5 seeds trained on set-valued oracle labels (every max-F1 within-budget path, 745k states); validation AUC 0.436 ± 0.003 vs best fixed strategy 0.340 and oracle 0.643 (plan's single-path labels: 0.287); checkpoints in `reports/stage10/` (`reports/STAGE_10_REPORT.md`) |
| 11 | PPO-Lagrangian (simulator) | Done, negative result: OmniSafe PPOLag from each BC seed (~5M episodes, policy heads only) gives validation AUC 0.434 ± 0.002 vs BC 0.436 (−0.005 to +0.003 per seed) while training-question AUC rises (memorisation of the deterministic cache); spend ~0.5 B_0 so the cost constraint never binds. BC carried forward; checkpoints in `reports/stage11/` (`reports/STAGE_11_REPORT.md`) |
| 12 | Live fine-tuning | Done: the 500 live_ft questions' full trees run fresh on Kaggle (3 rounds, 22,500 calls), then PPOLag fine-tuning from each BC seed (lr 3e-5, 8 passes of 1,500 episodes); final checkpoints chosen by validation AUC: 4 of 5 seeds fine-tuned, AUC 0.437 ± 0.002 vs BC 0.436 (gains within selection noise); `reports/stage12/final_seed{0..4}.pt` (`reports/STAGE_12_REPORT.md`) |
| 13 | Baselines | Done: B1–B11 as simulator policies with one shared budget-fallback rule, knobs chosen per test budget on train_pool, one validation row each in our format (`reports/stage13/results.csv`, 38 methods). Ours 0.437 ± 0.002 AUC ties the best heuristics (B5 confidence stop 0.437, B2 0.437); B9 (our code, tier fixed to L) 0.447 but overspends more (4.8% vs 1.6%); B11 random 0.340; oracle 0.643. B12 Search-R1 (released v0.2 3B/7B PPO/GRPO checkpoints, 5 Kaggle rounds): 7B PPO F1 0.614 as run at 9.8 c_ref per question, best hard-budget AUC 0.334; PPO EM within about 0.04 of the paper. AutoSearch and Router-R1 dropped (no checkpoint / paid APIs) (`reports/STAGE_13_REPORT.md`) |
| 14 | Evaluation runs | Done: one frozen runner (code hash checked before every test run) writes per-question rows for every method on the 7 test sets (3,125 questions) at 6 budgets, 5 seeds; E1 test AUC ours 0.347 ± 0.003 vs best baseline B5 0.359, B9-L 0.366, oracle 0.556; E2 one budget policy 0.015 F1 below six per-budget policies, works at 0.35x/16x; E3 depth follows budget not hops; E4 no-budget-input −0.012, no query embedding +0.017 (0.364; validation agrees), PPO fixed penalty / from scratch ±0.000; E5 no extra drop on unseen sets; E6 ranking stable under 2 other price tables (BM25, 72B not run); E7 30 traces; B12 Search-R1 on all 7 sets via the Kaggle API (`reports/STAGE_14_REPORT.md`) |
| 15 | Statistics, figures, tables | Done: 95% seed CIs, paired bootstrap over questions (10,000) with Holm across 7 sets, 7 LaTeX tables and 5 PDF figures rebuilt by `python scripts/s15_stats.py all` (or `make all`) from committed `reports/stage15/data/`; H1 partly, H2 partly, H3 not, H4 partly, H5 partly supported (`reports/STAGE_15_REPORT.md`) |
| 16 | Release and thesis | Done, supervisor review pending: a fresh clone reproduces the NQ, 2 x c_ref, seed-0 cell exactly with `python scripts/s16_reproduce.py` (F1 0.475, cost 1.286 c_ref); code, checkpoints, prices and per-question data released, the outcome cache not (licences, see THIRD_PARTY.md) but rebuilt by Stage 6; thesis draft in `thesis/` (35 pages, every result `\input` from `reports/stage15/`) and paper draft in `paper/` (IEEE) ([report](reports/STAGE_16_REPORT.md)) |
| 17 | Post-freeze improvement | Done after the Stage 14 freeze, reported separately: the controller without the question embedding, retrained with fresh seeds 5-9 and chosen on validation (0.449 vs 0.437), reaches test AUC **0.364 ± 0.001**, above every heuristic baseline (B5 0.359; significantly better on TriviaQA and MuSiQue, not worse on any set) and the Stage 12 controller (0.347; better on 6 of 7 sets). Seed ensemble and per-budget bias were rejected on validation and add nothing on test ([report](reports/STAGE_17_REPORT.md)) |
| 18 | Value-model controller | Done after the freezes, negative result: an outcome predictor (transferable features only) with a budget planner reaches validation AUC 0.445, below Stage 17 (0.449), so it is not adopted; its single test run (0.366) is level with Stage 17 (no set significantly different). The predictor explains little of the F1 variance (squared error 0.177 vs 0.212), the limit every method here shares ([report](reports/STAGE_18_REPORT.md)) |
| 19 | Twice the training data | Done after the freezes, **adopted**: 5,000 more NQ + HotpotQA training questions with their own outcome cache (30.8 Kaggle GPU-h); the Stage 17 controller retrained on 10,000 questions (seeds 10-14) reaches validation AUC 0.451 vs 0.449 (every seed above), so it becomes the primary method; test AUC **0.366 ± 0.0003** vs Stage 17 0.364 (higher on 4 sets, none significant after Holm) and B5 0.359 (significantly better on TriviaQA and MuSiQue, not worse on any). A small, consistent gain at high cost ([report](reports/STAGE_19_REPORT.md)) |

Conventions: seed 42 for data sampling, 0–4 for training; questions are keyed
`<dataset>-<flashrag id>` (e.g. `nq-train_0`) and read only through `data/splits/`;
each stage writes `reports/STAGE_N_REPORT.md`.
