# ====================================================================================================
# Stage 19: Twice the training data (post-freeze)
# Source: scripts/s19_train.py (reference copy; the code that runs is the original)
# Role in this stage: Oracle labels for the new questions joined to Stage 10's, retrains the Stage 17 controller on 10,000 questions (seeds 10-14), decides on validation, freezes and runs the test sets once.
# ====================================================================================================

"""Stage 19 (after the Stage 14, 17 and 18 freezes): retrain the Stage 17 controller on twice the training data.

    python scripts/s19_train.py data                 # oracle set labels for train_pool2, joined to Stage 10's
    python scripts/s19_train.py train --seed=10      # ... --seed=14: no-query BC, same trainer and hyperparameters
    python scripts/s19_train.py tune                 # validation AUC; the adoption rule below decides
    python scripts/s19_train.py freeze               # code, configs, checkpoints and decision hashed
    python scripts/s19_train.py test                 # one run on the 7 test sets (refuses if anything changed)

Data. train_pool2 (scripts/s19_data.py) is 5,000 more NQ + HotpotQA training questions with their own outcome
cache, built exactly as the earlier caches. Each gets 20 budgets B_0 ~ U[0.5, 12] x c_ref (as Stage 7 did for
train_pool, but a new seed, 19) and set-valued oracle labels (s10_bc.set_data). They are appended to Stage
10's labels for train_pool, so the controller sees 10,000 training questions instead of 5,000.

Controller. Stage 17's primary method unchanged: behaviour cloning with the 64 question-embedding columns
zeroed (variant "no_query"), single seeds, no ensemble or bias. Fresh seeds 10-14 (0-4: Stage 14, 5-9:
Stage 17). Validation split, budgets and early stopping are the same as before.

Rule fixed before the test run: Stage 19 replaces Stage 17 as the primary method only if its mean
validation AUC over the five seeds is above Stage 17's (0.4489). The test sets are run once either way and
reported next to Stage 17 and B5.

Outputs: data/stage19/train/ (labels, checkpoints, tuning.json, manifest.json, test rows),
reports/stage19/summary.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s14_eval as E  # noqa: E402
import s17_improve as S17  # noqa: E402
from budgetrag.config import load_config, repo_path  # noqa: E402
from budgetrag.controller.variants import load_variant  # noqa: E402
from budgetrag.env import load_mask  # noqa: E402
from budgetrag.eval.stats import holm, paired_bootstrap, seed_ci  # noqa: E402

VARIANT = "no_query"
SEEDS = [10, 11, 12, 13, 14]
LABEL_SEED = 19
S17_VAL_AUC = 0.44885520015947183         # data/stage17/tuning.json, val_auc.single_mean
FROZEN_FILES = ["scripts/s19_train.py", "scripts/s19_data.py", "scripts/s17_improve.py", "scripts/s14_eval.py",
                "scripts/s10_bc.py"]
FROZEN_DIRS = ["src", "configs"]
W = "data/stage19"


def out(cfg=None) -> Path:
    p = repo_path(f"{W}/train")
    p.mkdir(parents=True, exist_ok=True)
    return p


def ck_path(cfg, seed: int) -> Path:
    return out() / "train" / f"{VARIANT}_seed{seed}.pt"


# ---- data -------------------------------------------------------------------------------------------

def cmd_data(cfg) -> None:
    from s10_bc import load_data, save_data, set_data
    from s19_data import cfg19
    t0 = time.time()
    view = str(cfg.env.view)
    mask, cr = load_mask(cfg, view), E.c_ref_view(cfg, view)
    a = E.arr(cfg19(), "train_pool2", view)
    lo, hi = (float(x) for x in cfg.cost.train_budget)
    rng = np.random.default_rng(LABEL_SEED)
    draws = [rng.uniform(lo, hi, len(a.qids)) * cr for _ in range(int(cfg.env.oracle_budgets_per_q))]
    new = set_data(a, mask, cr, draws)
    old = load_data(repo_path(cfg.bc.out) / "bc_train.npz")
    if new.obs.shape[1] != old.obs.shape[1]:
        raise SystemExit(f"observation sizes differ: {new.obs.shape[1]} vs {old.obs.shape[1]}")
    both = old.concat(new)
    save_data(out() / "bc_train.npz", both)
    info = {"train_pool2_questions": len(a.qids), "draws": len(draws), "label_seed": LABEL_SEED,
            "states_train_pool": len(old), "states_train_pool2": len(new), "states_total": len(both),
            "mean_set_size_new": float(new.target.sum(1).mean()) if new.target is not None else None,
            "seconds": round(time.time() - t0, 1)}
    (out() / "bc_train.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


# ---- training ---------------------------------------------------------------------------------------

def cmd_train(cfg, seed: int) -> None:
    if seed not in SEEDS:
        raise SystemExit(f"fresh seeds only: {SEEDS}")
    if not (out() / "bc_train.npz").exists():
        raise SystemExit("run data first")
    E.out_dir = lambda c: out()               # same trainer, own folder; labels = the joined set
    E.cmd_train(load_config([f"bc.out={W}/train"]), VARIANT, seed)


def load_nets(cfg) -> list[torch.nn.Module]:
    nets = []
    for s in SEEDS:
        p = ck_path(cfg, s)
        if not p.exists():
            raise SystemExit(f"missing {p}: run train --seed={s} first")
        nets.append(load_variant(torch.load(p, map_location="cpu", weights_only=False)))
    return nets


def cmd_tune(cfg) -> None:
    from budgetrag.eval.curves import auc
    view = str(cfg.env.view)
    mask, cr, mults = load_mask(cfg, view), E.c_ref_view(cfg, view), E.test_mults(cfg)
    va = E.arr(cfg, str(cfg.bc.val_split))
    nets = load_nets(cfg)
    f1 = [[float(S17.episodes(va, mask, cr, S17.single_policy(n), m)["f1"].mean()) for m in mults] for n in nets]
    aucs = [auc(mults, x) for x in f1]
    mean = float(np.mean(aucs))
    res = {"seeds": SEEDS, "mults": mults, "val_f1": f1, "val_auc": aucs, "val_auc_mean": mean,
           "stage17_val_auc": S17_VAL_AUC,
           "decision": {"adopted": bool(mean > S17_VAL_AUC),
                        "primary": "stage19" if mean > S17_VAL_AUC else "stage17"}}
    (out() / "tuning.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"validation AUC {mean:.4f} (seeds {min(aucs):.4f}-{max(aucs):.4f}) vs Stage 17 {S17_VAL_AUC:.4f}: "
          f"{'adopted' if mean > S17_VAL_AUC else 'not adopted'}")


# ---- freeze and test --------------------------------------------------------------------------------

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(cfg) -> dict:
    files = [ROOT / f for f in FROZEN_FILES]
    for d in FROZEN_DIRS:
        files += sorted(x for x in (ROOT / d).rglob("*") if x.is_file() and "__pycache__" not in x.parts)
    code = {str(f.relative_to(ROOT)).replace("\\", "/"): sha(f) for f in files}
    arts = {p.name: sha(p) for p in [ck_path(cfg, s) for s in SEEDS] + [out() / "tuning.json"]}
    return {"code": code, "artefacts": arts}


def cmd_freeze(cfg) -> None:
    m = manifest(cfg)
    m["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out() / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"frozen: {len(m['code'])} code files, {len(m['artefacts'])} artefacts")


def cmd_test(cfg) -> None:
    mf = out() / "manifest.json"
    if not mf.exists():
        raise SystemExit("run freeze first")
    frozen, now = json.loads(mf.read_text(encoding="utf-8")), manifest(cfg)
    diff = [k for k in set(frozen["code"]) | set(now["code"]) if frozen["code"].get(k) != now["code"].get(k)]
    diff += [k for k in frozen["artefacts"] if frozen["artefacts"][k] != now["artefacts"].get(k)]
    if diff:
        raise SystemExit(f"changed since freeze: {sorted(diff)[:10]}")
    done = out() / "test_rows.parquet"
    if done.exists():
        raise SystemExit(f"{done} exists: the test sets are run once")
    view = str(cfg.env.view)
    mask, cr, mults = load_mask(cfg, view), E.c_ref_view(cfg, view), E.test_mults(cfg)
    nets = load_nets(cfg)
    rows = []
    for split in E.test_splits(cfg):
        a = E.arr(cfg, split, view)
        for m in mults:
            for s, n in zip(SEEDS, nets):
                r = S17.episodes(a, mask, cr, S17.single_policy(n), m)
                rows.append(pd.DataFrame({"run": f"seed{s}", "dataset": split[5:], "qid": a.qids, "budget": m,
                                          "f1": r["f1"], "cost": r["cost"] / cr, "over": r["over"],
                                          "searches": r.get("depth", np.full(len(a.qids), np.nan))}))
        print(f"{split} done", flush=True)
    rows = pd.concat(rows, ignore_index=True)
    rows.to_parquet(done)
    summarise(cfg, rows, mults)


def summarise(cfg, rows: pd.DataFrame, mults) -> None:
    pq = S17.per_question
    q = pd.read_parquet(repo_path(cfg.paths.reports) / "stage15" / "data" / "questions.parquet")
    q = q[q.view == "primary"]
    s17 = pd.read_parquet(repo_path("data/stage17/test_rows.parquet"))
    s17 = s17[s17.run.str.startswith("seed")]
    sets = sorted(rows.dataset.unique())
    tun = json.loads((out() / "tuning.json").read_text(encoding="utf-8"))
    ref = {"Stage 17": lambda ds: pq(s17[s17.dataset == ds], mults),
           "B5": lambda ds: pq(q[(q.method == S17.COMPARE["B5"]) & (q.dataset == ds)], mults)}
    res = {"mults": mults, "decision": tun["decision"], "val_auc_mean": tun["val_auc_mean"],
           "stage17_val_auc": S17_VAL_AUC, "auc": {}, "vs": {}}
    res["auc"]["Stage 19"] = {ds: float(pq(rows[rows.dataset == ds], mults).mean()) for ds in sets}
    for k, f in ref.items():
        res["auc"][k] = {ds: float(f(ds).mean()) for ds in sets}
    for k in res["auc"]:
        res["auc"][k]["mean"] = float(np.mean([res["auc"][k][ds] for ds in sets]))
    seed_aucs = [float(np.mean([pq(rows[(rows.run == f"seed{s}") & (rows.dataset == ds)], mults).mean()
                                for ds in sets])) for s in SEEDS]
    res["seeds"] = {"per_seed": seed_aucs, "mean": seed_ci(seed_aucs)[0], "ci": seed_ci(seed_aucs)[1]}
    for k, f in ref.items():
        tests = []
        for ds in sets:
            a = pq(rows[rows.dataset == ds], mults)
            tests.append(paired_bootstrap(a.to_numpy(), f(ds).reindex(a.index).to_numpy()))
        adj = holm([t["p"] for t in tests])
        res["vs"][f"Stage 19 vs {k}"] = {ds: {"diff": t["diff"], "lo": t["lo"], "hi": t["hi"], "p_holm": float(p)}
                                         for ds, t, p in zip(sets, tests, adj)}
    res["cost"] = {"mean_cost_cref": float(rows.cost.mean()), "over": float(rows.over.mean()),
                   "by_budget": {str(m): float(rows[rows.budget == m].cost.mean()) for m in mults}}
    res["f1_by_budget"] = {str(m): float(rows[rows.budget == m].f1.mean()) for m in mults}
    res["f1_by_budget_stage17"] = {str(m): float(s17[s17.budget == m].f1.mean()) for m in mults}
    rp = repo_path(cfg.paths.reports) / "stage19"
    rp.mkdir(parents=True, exist_ok=True)
    (rp / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v["mean"] for k, v in res["auc"].items()}, indent=1))


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    opts = {k[2:]: v for k, v in (x.split("=", 1) for x in rest if x.startswith("--"))}
    cfg = load_config([x for x in rest if not x.startswith("--")])
    if cmd == "data":
        cmd_data(cfg)
    elif cmd == "train":
        cmd_train(cfg, int(opts["seed"]))
    elif cmd == "tune":
        cmd_tune(cfg)
    elif cmd == "freeze":
        cmd_freeze(cfg)
    elif cmd == "test":
        cmd_test(cfg)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
