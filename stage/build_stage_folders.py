"""Copy each stage's code into stage/stage N/, with a short comment header on every code file.

Run from the repo root:  python stage/build_stage_folders.py

The copies are a reading aid, grouped by the stage that introduced each file. The code that actually
runs stays in src/, scripts/, kaggle/, configs/ and tests/; edit it there and re-run this script to
refresh the copies. Prompt templates, notebooks and Markdown files are copied unchanged (a comment
line would change what they are). Each stage's README.md is written by hand and is not touched here.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stage"

TITLES = {
    0: "Project and environment setup",
    1: "Data acquisition and frozen splits",
    2: "Retrieval infrastructure and retrieval cache",
    3: "Model serving, prompts and scoring",
    4: "Pilot run and the tier-gap gate",
    5: "Cost model, price table and budgets",
    6: "Building the outcome cache",
    7: "Simulator, oracle and the faithfulness gate",
    8: "Features and the complexity classifier",
    9: "Controller network and action masking",
    10: "Behaviour cloning",
    11: "PPO-Lagrangian in the simulator",
    12: "Live fine-tuning",
    13: "Baselines",
    14: "Evaluation runs and experiments",
    15: "Statistics, figures and tables",
    16: "Packaging, release and thesis writing",
    17: "Post-freeze improvement (no query embedding)",
    18: "Value-model controller (post-freeze)",
    19: "Twice the training data (post-freeze)",
}

# stage -> [(path in the repo, what the file does in this stage)]
FILES: dict[int, list[tuple[str, str]]] = {
    0: [
        ("pyproject.toml", "Package definition: `pip install -e .` makes src/budgetrag importable in every later stage."),
        ("envs/local.yml", "Conda environment for the workstation (Python 3.10, torch, OmniSafe 0.5, pandas 2.0.3, hydra)."),
        ("envs/kaggle-requirements.txt", "Pinned packages for the separate Python 3.12 vLLM env on Kaggle (vLLM 0.6.6, pyarrow 17)."),
        ("configs/config.yaml", "The one Hydra config every script reads (paths, models, splits, prices, training settings). "
                                "Started here; later stages added their own sections. This copy is the current version."),
        ("configs/profile/lite.yaml", "Lite profile: the model tiers and split sizes that fit Kaggle's 2x T4 (the profile actually run)."),
        ("configs/profile/full.yaml", "Full profile: the plan's original 3B / 7B / 32B tiers and full split sizes (kept for reference)."),
        ("src/budgetrag/__init__.py", "Package marker for the thesis code."),
        ("src/budgetrag/config.py", "load_config() composes configs/ with Hydra; repo_path() and git_hash() are used by every script."),
        ("scripts/s00_check_env.py", "Records the hardware and software of the machine and runs the import smoke tests."),
        ("scripts/s00_fetch_third_party.py", "Clones the reused repositories (Search-R1, FlashRAG, Adaptive-RAG, RouteLLM, ...) at pinned commits."),
        ("kaggle/smoke_tier.py", "Kaggle smoke test: loads one model tier with vLLM and asks 'What is the capital of France?' twice."),
        ("kaggle/stage0_smoke.ipynb", "The Kaggle notebook that ran the smoke test for every tier."),
        ("tests/test_smoke.py", "Checks the local environment imports and that the config composes."),
        ("THIRD_PARTY.md", "Every reused repository, its pinned commit and licence."),
        ("third_party/README.md", "How third_party/ is filled (by the fetch script, not git submodules)."),
    ],
    1: [
        ("scripts/s01_make_splits.py", "Downloads the FlashRAG questions, samples the splits with seed 42, writes the frozen ID lists and questions.parquet."),
        ("src/budgetrag/data/__init__.py", "Package marker for the data module."),
        ("src/budgetrag/data/flashrag.py", "Downloads and reads the FlashRAG benchmark files into one record format."),
        ("src/budgetrag/data/splits.py", "Deterministic, disjoint split sampling and reading/writing the frozen ID list files."),
        ("tests/test_splits.py", "No ID in two splits, every test ID exists, every question has gold answers."),
    ],
    2: [
        ("scripts/s02_build_retrieval_cache.py", "Retrieves the top-10 E5 passages for every question in every split and stores passages once."),
        ("src/budgetrag/retrieval/__init__.py", "Package marker for retrieval."),
        ("src/budgetrag/retrieval/e5.py", "E5-base-v2 query encoder matching Search-R1's retrieval server, runnable on CPU."),
        ("src/budgetrag/retrieval/flat_index.py", "Exact inner-product search over Search-R1's 60 GB flat index, streamed from disk."),
        ("src/budgetrag/retrieval/corpus.py", "Random access to the 21M-passage Wikipedia 2018 corpus."),
        ("src/budgetrag/retrieval/memo.py", "SQLite memo: an exact query string is searched once and reused forever after."),
        ("src/budgetrag/retrieval/client.py", "retrieve(queries, k): the single entry point later stages use for search."),
        ("tests/test_retrieval.py", "Flat search equals FAISS, the memo returns identical results, K-slicing is consistent."),
    ],
    3: [
        ("configs/prompts/v1/answer.txt", "Prompt: question + numbered passages -> short answer."),
        ("configs/prompts/v1/answer_nodocs.txt", "Prompt: closed-book answer (no retrieval)."),
        ("configs/prompts/v1/tentative.txt", "Prompt: AutoSearch-style intermediate (tentative) answer."),
        ("configs/prompts/v1/subquery.txt", "Prompt: write one search query for the missing fact."),
        ("src/budgetrag/llm/__init__.py", "Package marker for the LLM side."),
        ("src/budgetrag/llm/prompts.py", "Renders the prompt templates with Search-R1's passage format."),
        ("src/budgetrag/llm/client.py", "generate(tier, prompts, ...): vLLM wrapper returning text, token counts and mean log-prob."),
        ("src/budgetrag/eval/__init__.py", "Package marker for evaluation."),
        ("src/budgetrag/eval/answers.py", "Turns raw model output into the answer string that is scored."),
        ("src/budgetrag/eval/metrics.py", "EM and token F1 imported from Search-R1 / FlashRAG (not rewritten)."),
        ("scripts/s03_build_prompts.py", "Workstation side: renders the validation prompts that Kaggle runs."),
        ("scripts/s03_score.py", "Workstation side: scores the Kaggle outputs and writes the Stage 3 report."),
        ("kaggle/stage3_generate.py", "Kaggle side: runs every Stage 3 job on one tier."),
        ("kaggle/run_stage3.sh", "One-command Stage 3 runner on Kaggle."),
        ("kaggle/make_stage3_notebook.py", "Writes kaggle/stage3.ipynb from code so its cells are reviewable."),
        ("kaggle/stage3.ipynb", "The Stage 3 Kaggle notebook."),
        ("tests/test_llm.py", "Answer extraction edge cases, reused EM/F1, prompt rendering, the vLLM wrapper with a fake engine."),
    ],
    4: [
        ("src/budgetrag/cache/__init__.py", "Package marker for the decision tree / outcome cache."),
        ("src/budgetrag/cache/tree.py", "The 15-node decision tree of one question (depth 0-3, K = 3 or 5 at each step)."),
        ("scripts/s04_pilot.py", "Pilot: 9 configurations (3 tiers x 3 retrieval depths), the tier-gap gate, the cost projection."),
        ("kaggle/run_jobs.py", "Generic Kaggle job runner (used from Stage 4 on): runs one tier over a job file."),
        ("kaggle/run_stage4.sh", "Kaggle runner for the three pilot rounds, two one-GPU tiers at a time."),
        ("tests/test_tree.py", "Tree shape and the pilot job builder."),
    ],
    5: [
        ("configs/prices/primary_2026-11-29.yaml", "Primary price table: measured T4 GPU-seconds per token at $0.35 per GPU-hour."),
        ("configs/prices/secondary.yaml", "Secondary price table (Fireworks size bands), for the robustness experiment."),
        ("src/budgetrag/cost/__init__.py", "Package marker for the cost model."),
        ("src/budgetrag/cost/prices.py", "Loads a price table."),
        ("src/budgetrag/cost/model.py", "Cost of one call, one step and one path; c_ref and the budget grid."),
        ("scripts/s05_cost.py", "Costs every pilot call three ways, sets c_ref and the budgets, writes the report."),
        ("tests/test_cost.py", "Costs add up over calls; changing the price file changes costs and nothing else."),
    ],
    6: [
        ("src/budgetrag/cache/build.py", "Builds trees of LLM calls level by level, with a generation store that reuses finished calls."),
        ("scripts/s06_cache.py", "Workstation side of the cache build: writes each round's jobs, ingests outputs, runs searches."),
        ("scripts/s06_build.py", "Assembles the final cache: one row per (question, node, tier) with F1, tokens and costs."),
        ("scripts/publish_jobs.sh", "Publishes job files to the stage6-jobs branch so the Kaggle notebook can clone them."),
        ("kaggle/run_round.sh", "Runs every tier of one job file on Kaggle's two T4s."),
        ("kaggle/run_stage6.sh", "Kaggle entry point: clone the jobs branch, run one round, zip the outputs."),
        ("tests/test_cache.py", "15 nodes per question, no duplicate passages, depth-1 nodes equal the question's top-3 / top-5."),
    ],
    7: [
        ("src/budgetrag/env/__init__.py", "Package marker for the simulator."),
        ("src/budgetrag/env/arrays.py", "Loads one split's cache into dense arrays indexed by (question, node, tier)."),
        ("src/budgetrag/env/mask.py", "Hard-budget action mask from 95th-percentile cost estimates."),
        ("src/budgetrag/env/sim.py", "Vectorised cache simulator (Gymnasium API): RETRIEVE(3/5) or ANSWER(S/M/L), reward = F1."),
        ("src/budgetrag/env/oracle.py", "Oracle: best F1 over every within-budget path and tier, cheapest among ties."),
        ("src/budgetrag/env/policies.py", "Seeded random policies over allowed actions (faithfulness gate, sanity baselines)."),
        ("scripts/s07_sim.py", "Simulator speed, oracle labels for the training pool, oracle and random curves, report."),
        ("scripts/s07_gate.py", "Faithfulness gate: the same episodes in the simulator and live, compared answer by answer."),
        ("tests/test_env.py", "Budget never exceeded under the mask, episodes end within 4 steps, oracle >= every fixed path."),
    ],
    8: [
        ("src/budgetrag/features/__init__.py", "Package marker for the features."),
        ("src/budgetrag/features/build.py", "The 82 budget-free observation features of one tree node (query, complexity, evidence, confidence, progress)."),
        ("src/budgetrag/features/classifier.py", "Runs the Adaptive-RAG complexity classifier at inference time."),
        ("scripts/s08_features.py", "PCA of question embeddings, features for every cache node, the cache = live check."),
        ("kaggle/stage8_classify.py", "Kaggle side: class probabilities for every question from the trained classifier."),
        ("kaggle/run_stage8.sh", "Kaggle job: trains Adaptive-RAG's classifier with its own script, then scores our questions."),
        ("envs/adaptive-rag-classifier.txt", "Pinned packages for Adaptive-RAG's classifier training."),
        ("tests/test_features.py", "84 dimensions, no NaN, features from cache equal features computed live."),
    ],
    9: [
        ("src/budgetrag/controller/__init__.py", "Package marker for the controller."),
        ("src/budgetrag/controller/net.py", "Controller network: 84 features -> trunk -> stop / K / tier heads -> masked 5-way distribution + value heads."),
        ("kaggle/run_stage9.sh", "Kaggle job: runs the controller tests on a GPU for the speed check."),
        ("tests/test_controller.py", "Probabilities sum to 1, masked actions get 0, gradients reach every head, speed."),
    ],
    10: [
        ("src/budgetrag/controller/bc.py", "Behaviour cloning: set-valued oracle labels, the -log P(set) loss, training with early stopping."),
        ("src/budgetrag/eval/curves.py", "F1-cost curves, their AUC, and the fixed-strategy baselines B1-B3 from the cache."),
        ("scripts/s10_bc.py", "Builds the BC dataset, trains 5 seeds, evaluates on validation, writes the report."),
        ("tests/test_bc.py", "BC data, set labels, the loss, evaluation and the AUC."),
    ],
    11: [
        ("src/budgetrag/controller/omnisafe_env.py", "Registers the cache simulator as an OmniSafe environment (reward F1, cost c_t / B_0)."),
        ("src/budgetrag/controller/ppo_lag.py", "PPO-Lagrangian on OmniSafe's PPOLag with our masked network as the actor."),
        ("scripts/s11_ppo.py", "Tuning runs, 5 seeds from the BC checkpoints, validation every 50 epochs, report."),
        ("tests/test_ppo_lag.py", "The OmniSafe environment, the masked policy adapter and a short PPOLag run."),
    ],
    12: [
        ("scripts/s12_live.py", "Builds the live_ft questions' trees with fresh calls, then fine-tunes each seed with PPOLag on them."),
        ("scripts/s12_report.py", "Before/after table per seed and the final checkpoints final_seed{0..4}.pt."),
        ("tests/test_live.py", "The live_ft tree is built with Stage 6's machinery in its own directories."),
    ],
    13: [
        ("src/budgetrag/baselines/__init__.py", "Package marker for the baselines."),
        ("src/budgetrag/baselines/policies.py", "B1-B8 as simulator policies (fixed plans, confidence stop) with the shared budget fallback."),
        ("src/budgetrag/baselines/cascade.py", "B7: FrugalGPT-style cascade S -> M -> L at a fixed node."),
        ("src/budgetrag/baselines/routellm.py", "B6: RouteLLM's matrix-factorisation router, trained with its own code on our tier labels."),
        ("src/budgetrag/baselines/restrict.py", "B9 / B10: our method with the tier or the depth fixed (a restricted action mask)."),
        ("src/budgetrag/baselines/run.py", "Runs a method on a split and returns rows in the common output format; per-budget knob choice."),
        ("scripts/s13_baselines.py", "Caches inputs, trains B9 / B10, runs every cache baseline on validation."),
        ("scripts/s13_agents.py", "B12: Search-R1's released agents, one Kaggle round per turn with search on the workstation."),
        ("scripts/s13_report.py", "Merges every method into results.csv and writes STAGE_13_REPORT.md."),
        ("tests/test_baselines.py", "Fallback rule, fixed plans, confidence stop, cascade, restricted masks, RouteLLM wiring."),
    ],
    14: [
        ("src/budgetrag/eval/run.py", "Per-question rows in the plan's format: tokens, calls and estimated latency from the logged calls."),
        ("src/budgetrag/controller/variants.py", "E4 variants: separate trunks, dropped input groups, no action mask."),
        ("scripts/s14_eval.py", "Trains the E2/E4 variants, freezes the code, runs every method on the 7 test sets."),
        ("scripts/s14_report.py", "STAGE_14_REPORT.md: E1-E7 tables, summary findings and the 30 decision traces."),
        ("tests/test_eval_run.py", "Variant networks, the no-mask table and the row format."),
    ],
    15: [
        ("src/budgetrag/eval/stats.py", "Seed confidence intervals, paired bootstrap over questions, Holm correction, per-question AUC weights."),
        ("src/budgetrag/eval/plots.py", "The thesis figures: F1-cost curves, depth/tier by hops, ablation bars, PPO training."),
        ("scripts/s15_stats.py", "Builds the compact data, every LaTeX table and figure, and the hypothesis paragraphs."),
        ("Makefile", "make data / tables / figures / report / all."),
        ("tests/test_stats.py", "AUC weights, t-intervals, bootstrap and Holm."),
    ],
    16: [
        ("scripts/s16_reproduce.py", "Final check: reruns a released checkpoint on one test set and budget and compares with the table."),
        ("THIRD_PARTY.md", "Licences of every model, dataset and reused repository, and what this repository releases."),
    ],
    17: [
        ("scripts/s17_improve.py", "Retrains the controller without the question embedding (fresh seeds), tests the seed ensemble and per-budget bias on validation, freezes and runs the test sets once."),
    ],
    18: [
        ("scripts/s18_value.py", "Outcome predictor and planner: predicts every reachable outcome from transferable features, plans within the budget; knobs on validation, one frozen test run."),
    ],
    19: [
        ("scripts/s19_data.py", "5,000 new NQ + HotpotQA training questions (train_pool2): split, root search, embeddings, complexity, then the Stage 6 rounds and cache build pointed at data/stage19/."),
        ("kaggle/stage19/drive.sh", "Runs the three Kaggle cache rounds end to end (push, poll, download, unpack) with the local sub-query searches in between, then builds the cache."),
        ("kaggle/stage19/make_kernel.py", "Writes the Kaggle notebook and kernel metadata for one Stage 19 cache session."),
        ("scripts/s19_train.py", "Oracle labels for the new questions joined to Stage 10's, retrains the Stage 17 controller on 10,000 questions (seeds 10-14), decides on validation, freezes and runs the test sets once."),
    ],
}

NO_HEADER = {".md", ".ipynb", ".json"}          # a comment would change what these files are
PROMPT_DIR = "configs/prompts/"                  # prompt text is sent to the model as is


def header(stage: int, path: str, role: str) -> list[str]:
    lines = [f"Stage {stage}: {TITLES[stage]}",
             f"Source: {path} (reference copy; the code that runs is the original)",
             f"Role in this stage: {role}"]
    width = max(len(x) for x in lines)
    bar = "=" * min(width, 100)
    return [bar, *lines, bar]


def with_header(text: str, stage: int, path: str, role: str) -> str:
    block = "".join(f"# {x}\n" for x in header(stage, path, role))
    if text.startswith("#!"):                    # keep a shebang on the first line
        first, _, rest = text.partition("\n")
        return f"{first}\n{block}\n{rest}"
    return f"{block}\n{text}"


def main() -> None:
    for n, title in TITLES.items():
        d = OUT / f"stage {n}"
        d.mkdir(parents=True, exist_ok=True)
        code = d / "code"
        if code.exists():
            shutil.rmtree(code)
        for path, role in FILES.get(n, []):
            src = ROOT / path
            dst = code / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix in NO_HEADER or path.startswith(PROMPT_DIR):
                shutil.copyfile(src, dst)
            else:
                dst.write_text(with_header(src.read_text(encoding="utf-8"), n, path, role), encoding="utf-8", newline="\n")
        print(f"stage {n}: {len(FILES.get(n, []))} files")


if __name__ == "__main__":
    main()
