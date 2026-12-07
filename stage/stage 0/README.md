# Stage 0: Project and environment setup

**Status: done** (commit 2a9c8f4 / 8b516f4) · Report: [reports/STAGE_0_REPORT.md](../../reports/STAGE_0_REPORT.md)

## Why this stage is needed

Every later stage depends on three things working the same way every time: a Python environment that
imports the same library versions, the reused research code (Search-R1, FlashRAG, Adaptive-RAG,
RouteLLM, ...) at fixed commits, and GPUs that can actually run the language models. If any of these
drift, results from different stages cannot be compared, and a failure in Stage 10 might really be a
version mismatch from Stage 0. Fixing the environment first is the cheapest place to catch that.

## Purpose

- Build the repository skeleton (`src/budgetrag`, `scripts/`, `configs/`, `tests/`).
- Create the environments: a local conda env on the workstation and a vLLM env on Kaggle.
- Pin every reused repository and record its licence in `THIRD_PARTY.md`.
- Run a smoke test that touches every component: imports, the config, and each model tier answering a question.

## What was expected (done-when)

All smoke tests pass, and a second person or a fresh machine can rebuild the environments from the lock files.
The plan asked for a model to answer "What is the capital of France?", `import omnisafe, gymnasium, faiss`
to succeed, and `pytest` to run.

## What was done and the outcome

- **Workstation** (Quadro P4000 8 GB, 64 GB RAM): conda env `budgetrag`, Python 3.10. 15/15 packages import, pytest passes.
- **Kaggle** (2x Tesla T4 16 GB): vLLM 0.6.6 in a separate Python 3.12 env. 5/5 packages import.
- **Model smoke test**: the 1.5B, 3B and 7B Qwen2.5 tiers each answered "Paris", correctly and identically on two runs (7B split across both GPUs).

Problems met and fixed along the way:

- The P4000 cannot run vLLM (it needs compute capability 7.0+), so **all LLM calls run on Kaggle** from here on.
- Kaggle's image is Python 3.13 but vLLM 0.6.6 needs 3.12 wheels, so vLLM lives in its own 3.12 env.
- pyarrow was pinned to 17 (vLLM pins NumPy 1.26); pandas to 2.0.3 (OmniSafe 0.5 requires it).
- faiss and torch clash over OpenMP on Windows, so the project never loads faiss alongside torch.

## Departures from the plan

- **Lite profile**: the plan assumed 4–8 GPUs of 80 GB with tiers 3B / 7B / 32B. Only Kaggle's 2x T4
  (30 GPU-hours a week) was available, so the project runs the lite profile (`configs/profile/lite.yaml`).
- Reused repositories are fetched by `scripts/s00_fetch_third_party.py` at pinned commits instead of git submodules.

## Files in `code/`

| File | Role |
|---|---|
| `pyproject.toml` | Makes `src/budgetrag` installable |
| `envs/local.yml`, `envs/kaggle-requirements.txt` | The two environments |
| `configs/config.yaml`, `configs/profile/*.yaml` | The single Hydra config and the lite / full profiles |
| `src/budgetrag/config.py` | `load_config`, `repo_path`, `git_hash`, used by every script |
| `scripts/s00_check_env.py` | Hardware/software record and import smoke test |
| `scripts/s00_fetch_third_party.py` | Clones the reused repos at pinned commits |
| `kaggle/smoke_tier.py`, `kaggle/stage0_smoke.ipynb` | Model smoke test on Kaggle |
| `tests/test_smoke.py` | Imports and config composition |
| `THIRD_PARTY.md`, `third_party/README.md` | Pinned commits and licences |

## Feeds into

Every later stage. The lite profile decided here fixes the split sizes in Stage 1 and the model tiers in Stages 3–4.
