# ====================================================================================================
# Stage 17: Post-freeze improvement (no query embedding)
# Source: scripts/s17_improve.py (reference copy; the code that runs is the original)
# Role in this stage: Retrains the controller without the question embedding (fresh seeds), tests the seed ensemble and per-budget bias on validation, freezes and runs the test sets once.
# ====================================================================================================

"""Stage 17 (after the Stage 14 freeze): steps 1-3 of the improvement plan.

    python scripts/s17_improve.py train --seed=5      # 1. the no-query-embedding controller, fresh seeds 5..9
    python scripts/s17_improve.py tune                # 2-3. seed ensemble + per-budget bias, chosen on validation
    python scripts/s17_improve.py freeze              # code, configs, checkpoints and the tuned biases hashed
    python scripts/s17_improve.py test                # one run on the 7 test sets (refuses if anything changed)

Why this is a separate stage: the Stage 14 test sets have already been read once, and the Stage 14 ablation
"E4 no query" (seeds 0-4) is where the idea came from. So nothing here reuses those checkpoints or looks at
the test sets before `freeze`: the controller is retrained with new seeds (5-9), and every choice (seeds,
ensemble, biases) is made on the training pool and the validation split only. `test` is run once and its
numbers are reported next to the Stage 14 results, labelled as a post-freeze run.

  1. Controller: Stage 10 behaviour cloning (set-valued oracle labels, same data and hyperparameters) with
     the 64 question-embedding columns zeroed (variant "no_query", s14_eval.variant_spec). No PPO or live
     fine-tuning: the Stage 14 ablations found neither changes test AUC.
  2. Seed ensemble: the five networks' action probabilities are averaged, then the masked argmax is taken.
  3. Per-budget bias: at each test budget multiple, two numbers are added to the ensemble's log-probabilities:
     s on the three ANSWER actions (s > 0 stops earlier) and t * (-1, 0, +1) on ANSWER(S, M, L) (t > 0 moves
     towards the large tier). They are picked from a 9 x 9 grid by validation F1 at that budget. The baselines
     had one knob chosen per budget; this gives the controller the same. A two-fold split of the validation
     questions (tune on one half, score on the other) estimates how much of the gain is selection noise.

Outputs: data/stage17/ (checkpoints, tuning.json, manifest.json, test rows), reports/stage17/summary.json.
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
from budgetrag.config import load_config, repo_path  # noqa: E402
from budgetrag.controller.variants import load_variant  # noqa: E402
from budgetrag.env import load_mask  # noqa: E402
from budgetrag.env.sim import rollout  # noqa: E402
from budgetrag.eval.curves import auc  # noqa: E402
from budgetrag.eval.stats import auc_weights, holm, paired_bootstrap, seed_ci  # noqa: E402

VARIANT = "no_query"
SEEDS = [5, 6, 7, 8, 9]
GRID = np.linspace(-2.0, 2.0, 9)
ANSWER = np.array([0.0, 0.0, 1.0, 1.0, 1.0])     # actions: RETRIEVE(3), RETRIEVE(5), ANSWER(S, M, L)
TILT = np.array([0.0, 0.0, -1.0, 0.0, 1.0])
FROZEN_FILES = ["scripts/s17_improve.py", "scripts/s14_eval.py", "scripts/s10_bc.py", "scripts/s13_baselines.py"]
FROZEN_DIRS = ["src", "configs"]
COMPARE = {"B5": "B5 confidence stop (chosen per budget)", "Stage 12": "Ours (Stage 12 final)",
           "B9-L": "B9 ours, tier fixed to L"}


def out(cfg) -> Path:
    p = repo_path(cfg.paths.data) / "stage17"
    p.mkdir(parents=True, exist_ok=True)
    return p


def ck_path(cfg, seed: int) -> Path:
    return out(cfg) / "train" / f"{VARIANT}_seed{seed}.pt"


# ---- 1. training ------------------------------------------------------------------------------------

def cmd_train(cfg, seed: int) -> None:
    if seed not in SEEDS:
        raise SystemExit(f"fresh seeds only: {SEEDS} (0-4 were used by Stage 14)")
    E.out_dir = lambda c: out(c)                 # same trainer, own output folder
    E.cmd_train(cfg, VARIANT, seed)


# ---- 2-3. ensemble and bias -------------------------------------------------------------------------

def load_nets(cfg) -> list[torch.nn.Module]:
    nets = []
    for s in SEEDS:
        p = ck_path(cfg, s)
        if not p.exists():
            raise SystemExit(f"missing {p}: run train --seed={s} first")
        nets.append(load_variant(torch.load(p, map_location="cpu", weights_only=False)))
    return nets


def ensemble_policy(nets, bias=(0.0, 0.0)):
    add = torch.as_tensor(bias[0] * ANSWER + bias[1] * TILT, dtype=torch.float32)

    def act(obs, mask, rng=None):
        with torch.no_grad():
            o, m = torch.as_tensor(obs), torch.as_tensor(mask)
            p = torch.stack([n(o, m)[0].exp() for n in nets]).mean(0)
            return (p.clamp_min(1e-30).log() + add).masked_fill(~m.bool(), -torch.inf).argmax(-1).numpy()
    return act


def single_policy(net):
    return ensemble_policy([net])


def episodes(a, mask, cr, policy, mult, q=None):
    q = np.arange(len(a.qids)) if q is None else q
    return rollout(a, mask, cr, policy, q, np.full(len(q), mult * cr))


def tune_one(a, mask, cr, nets, mult, q) -> tuple[tuple[float, float], np.ndarray]:
    """Grid search of (s, t) by mean F1 over the questions q; -> best pair, F1 grid."""
    g = np.zeros((len(GRID), len(GRID)))
    for i, s in enumerate(GRID):
        for j, t in enumerate(GRID):
            g[i, j] = episodes(a, mask, cr, ensemble_policy(nets, (s, t)), mult, q)["f1"].mean()
    i, j = np.unravel_index(np.argmax(g + 1e-9 * -(np.abs(GRID)[:, None] + np.abs(GRID)[None, :])), g.shape)
    return (float(GRID[i]), float(GRID[j])), g


def cmd_tune(cfg) -> None:
    t0 = time.time()
    view = str(cfg.env.view)
    mask, cr, mults = load_mask(cfg, view), E.c_ref_view(cfg, view), E.test_mults(cfg)
    va = E.arr(cfg, str(cfg.bc.val_split))
    nets = load_nets(cfg)
    Q = len(va.qids)
    rng = np.random.default_rng(17)
    half = rng.permutation(Q)
    folds = [np.sort(half[: Q // 2]), np.sort(half[Q // 2:])]
    res = {"seeds": SEEDS, "grid": GRID.tolist(), "mults": mults, "per_budget": []}
    for m in mults:
        single = [float(episodes(va, mask, cr, single_policy(n), m)["f1"].mean()) for n in nets]
        ens = float(episodes(va, mask, cr, ensemble_policy(nets), m)["f1"].mean())
        best, g = tune_one(va, mask, cr, nets, m, np.arange(Q))
        tuned = float(g[list(GRID).index(best[0]), list(GRID).index(best[1])])
        cv = []                                   # tune on one half, score on the other
        for k in (0, 1):
            b, _ = tune_one(va, mask, cr, nets, m, folds[k])
            other = folds[1 - k]
            cv.append((float(episodes(va, mask, cr, ensemble_policy(nets, b), m, other)["f1"].mean()),
                       float(episodes(va, mask, cr, ensemble_policy(nets), m, other)["f1"].mean())))
        cv_gain = float(np.mean([x - y for x, y in cv]))
        res["per_budget"].append({"mult": m, "single_f1": single, "ensemble_f1": ens, "bias": best,
                                  "tuned_f1": tuned, "cv_gain": cv_gain})
        print(f"x{m:g}: single {np.mean(single):.4f}, ensemble {ens:.4f}, bias {best} -> {tuned:.4f} "
              f"(held-out half gain {cv_gain:+.4f})", flush=True)
    pb = res["per_budget"]
    res["val_auc"] = {"single_mean": float(np.mean([auc(mults, [x["single_f1"][i] for x in pb])
                                                    for i in range(len(SEEDS))])),
                      "ensemble": auc(mults, [x["ensemble_f1"] for x in pb]),
                      "ensemble_bias": auc(mults, [x["tuned_f1"] for x in pb]),
                      "bias_cv_gain": auc(mults, [x["cv_gain"] for x in pb])}
    v = res["val_auc"]
    # Decision rule (fixed before any test run): keep a step only if it raises validation AUC, and keep the
    # bias only if it also helps on the held-out half (bias_cv_gain > 0).
    use_ens = v["ensemble"] > v["single_mean"]
    use_bias = use_ens and v["bias_cv_gain"] > 0 and v["ensemble_bias"] > v["ensemble"]
    res["decision"] = {"primary": "ensemble_bias" if use_bias else ("ensemble" if use_ens else "single_seeds"),
                       "ensemble_kept": bool(use_ens), "bias_kept": bool(use_bias)}
    res["seconds"] = round(time.time() - t0, 1)
    (out(cfg) / "tuning.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["val_auc"], indent=1))


# ---- freeze and test --------------------------------------------------------------------------------

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(cfg) -> dict:
    files = [ROOT / f for f in FROZEN_FILES]
    for d in FROZEN_DIRS:
        files += sorted(x for x in (ROOT / d).rglob("*") if x.is_file() and "__pycache__" not in x.parts)
    code = {str(f.relative_to(ROOT)).replace("\\", "/"): sha(f) for f in files}
    arts = {p.name: sha(p) for p in [ck_path(cfg, s) for s in SEEDS] + [out(cfg) / "tuning.json"]}
    return {"code": code, "artefacts": arts}


def cmd_freeze(cfg) -> None:
    m = manifest(cfg)
    m["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out(cfg) / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"frozen: {len(m['code'])} code files, {len(m['artefacts'])} artefacts")


def per_question(rows: pd.DataFrame, mults) -> pd.Series:
    """Per-question AUC over the test budgets (rows: qid, budget, f1; seeds averaged first)."""
    w = dict(zip(mults, auc_weights(mults)))
    r = rows[rows.budget.isin(mults)].groupby(["qid", "budget"]).f1.mean().reset_index()
    r["w"] = r.budget.map(w) * r.f1
    return r.groupby("qid").w.sum()


def cmd_test(cfg) -> None:
    mf = out(cfg) / "manifest.json"
    if not mf.exists():
        raise SystemExit("run freeze first")
    frozen = json.loads(mf.read_text(encoding="utf-8"))
    now = manifest(cfg)
    diff = [k for k in set(frozen["code"]) | set(now["code"]) if frozen["code"].get(k) != now["code"].get(k)]
    diff += [k for k in frozen["artefacts"] if frozen["artefacts"][k] != now["artefacts"].get(k)]
    if diff:
        raise SystemExit(f"changed since freeze: {sorted(diff)[:10]}")
    done = out(cfg) / "test_rows.parquet"
    if done.exists():
        raise SystemExit(f"{done} exists: the test sets are run once")
    view = str(cfg.env.view)
    mask, cr, mults = load_mask(cfg, view), E.c_ref_view(cfg, view), E.test_mults(cfg)
    nets = load_nets(cfg)
    tun = {x["mult"]: tuple(x["bias"]) for x in json.loads((out(cfg) / "tuning.json").read_text())["per_budget"]}
    rows = []
    for split in E.test_splits(cfg):
        a = E.arr(cfg, split, view)
        ds = split[5:]
        for m in mults:
            runs = [(f"seed{s}", single_policy(n)) for s, n in zip(SEEDS, nets)]
            runs += [("ensemble", ensemble_policy(nets)), ("ensemble_bias", ensemble_policy(nets, tun[m]))]
            for name, pol in runs:
                r = episodes(a, mask, cr, pol, m)
                rows.append(pd.DataFrame({"run": name, "dataset": ds, "qid": a.qids, "budget": m, "f1": r["f1"],
                                          "cost": r["cost"] / cr, "over": r["over"]}))
        print(f"{split} done", flush=True)
    rows = pd.concat(rows, ignore_index=True)
    rows.to_parquet(done)
    summarise(cfg, rows, mults)


def summarise(cfg, rows: pd.DataFrame, mults) -> None:
    q = pd.read_parquet(repo_path(cfg.paths.reports) / "stage15" / "data" / "questions.parquet")
    q = q[q.view == "primary"]
    sets = sorted(rows.dataset.unique())
    tun = json.loads((out(cfg) / "tuning.json").read_text(encoding="utf-8"))
    res = {"mults": mults, "decision": tun["decision"], "val_auc": tun["val_auc"], "auc": {}, "vs": {}}
    for name in ["ensemble", "ensemble_bias"]:
        res["auc"][name] = {ds: float(per_question(rows[(rows.run == name) & (rows.dataset == ds)], mults).mean())
                            for ds in sets}
    seed_aucs = [np.mean([per_question(rows[(rows.run == f"seed{s}") & (rows.dataset == ds)], mults).mean()
                          for ds in sets]) for s in SEEDS]
    res["auc"]["single_seeds"] = {"mean": seed_ci(seed_aucs)[0], "ci": seed_ci(seed_aucs)[1], "per_seed": seed_aucs}
    for k, meth in COMPARE.items():
        res["auc"][k] = {ds: float(per_question(q[(q.method == meth) & (q.dataset == ds)], mults).mean()) for ds in sets}
    sel = {"single_seeds": rows.run.str.startswith("seed"), "ensemble": rows.run == "ensemble",
           "ensemble_bias": rows.run == "ensemble_bias"}
    for name in sel:
        for k in ["B5", "Stage 12"]:
            tests = []
            for ds in sets:
                a = per_question(rows[sel[name] & (rows.dataset == ds)], mults)
                b = per_question(q[(q.method == COMPARE[k]) & (q.dataset == ds)], mults).reindex(a.index)
                tests.append(paired_bootstrap(a.to_numpy(), b.to_numpy()))
            adj = holm([t["p"] for t in tests])
            res["vs"][f"{name} vs {k}"] = {ds: {"diff": t["diff"], "lo": t["lo"], "hi": t["hi"], "p_holm": float(p)}
                                           for ds, t, p in zip(sets, tests, adj)}
    for name in ["ensemble", "ensemble_bias"]:
        x = rows[rows.run == name]
        res.setdefault("cost", {})[name] = {"mean_cost_cref": float(x.cost.mean()), "over": float(x.over.mean())}
    for k in res["auc"]:
        if k != "single_seeds":
            res["auc"][k]["mean"] = float(np.mean([res["auc"][k][ds] for ds in sets]))
    rp = repo_path(cfg.paths.reports) / "stage17"
    rp.mkdir(parents=True, exist_ok=True)
    (rp / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v.get("mean") for k, v in res["auc"].items()}, indent=1))


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    opts = {k[2:]: v for k, v in (x.split("=", 1) for x in rest if x.startswith("--"))}
    cfg = load_config([x for x in rest if not x.startswith("--")])
    if cmd == "train":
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
