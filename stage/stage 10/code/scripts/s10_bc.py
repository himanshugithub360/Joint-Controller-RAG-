# ====================================================================================================
# Stage 10: Behaviour cloning
# Source: scripts/s10_bc.py (reference copy; the code that runs is the original)
# Role in this stage: Builds the BC dataset, trains 5 seeds, evaluates on validation, writes the report.
# ====================================================================================================

"""Stage 10: behaviour cloning on the masked oracle.

    python scripts/s10_bc.py data      # replay Stage 7's train-pool oracle labels -> data/stage10/bc_train.npz
    python scripts/s10_bc.py train     # seeds 0-4 (seeds.train): bc_seed{s}.pt + history_seed{s}.json
    python scripts/s10_bc.py report    # reports/STAGE_10_REPORT.md, reports/stage10/

Validation (every epoch and in the report): greedy episodes in the simulator for every validation
question at each test budget (cost.test_budgets x c_ref); AUC as in budgetrag.eval.curves.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.controller import ControllerNet, n_params  # noqa: E402
from budgetrag.controller.bc import (BCData, action_accuracy, evaluate, optimal_sets, oracle_labels,  # noqa: E402
                                     replay, train)
from budgetrag.env import action_names, load_mask, load_split  # noqa: E402
from budgetrag.eval.curves import auc, fixed_curves  # noqa: E402


def out_dir(cfg) -> Path:
    d = repo_path(cfg.bc.out)
    d.mkdir(parents=True, exist_ok=True)
    return d


def c_ref(cfg) -> float:
    b5 = json.loads((repo_path(cfg.paths.reports) / "stage5" / "budgets.json").read_text(encoding="utf-8"))
    return float(b5[str(cfg.env.view)]["c_ref"])


def arrays(cfg, split: str):
    return load_split(cfg, split, str(cfg.env.view), features=True)


def mults(cfg) -> list[float]:
    return [float(m) for m in cfg.cost.test_budgets]


def save_data(path: Path, d: BCData) -> None:
    extra = {k: getattr(d, k) for k in ("target", "node") if getattr(d, k) is not None}
    np.savez_compressed(path, obs=d.obs, mask=d.mask, action=d.action, episode=d.episode, step=d.step, **extra)


def load_data(path: Path) -> BCData:
    z = np.load(path)
    return BCData(**{k: z[k] for k in ("obs", "mask", "action", "episode", "step", "target", "node") if k in z.files})


def set_data(a, m, cr, budgets_by_draw) -> BCData:
    """Set-valued oracle labels (controller.bc.optimal_sets) for each draw of per-question budgets."""
    d = None
    for b in budgets_by_draw:
        x = optimal_sets(a, m, cr, b)
        d = x if d is None else d.concat(x)
    return d


# ---- commands ---------------------------------------------------------------------------------

def cmd_data(cfg) -> None:
    t0 = time.time()
    a = arrays(cfg, "train_pool")
    m = load_mask(cfg, str(cfg.env.view))
    cr = c_ref(cfg)
    lab = pd.read_parquet(repo_path(cfg.env.outputs) / "oracle_train_pool.parquet")
    qi = pd.Index(a.qids).get_indexer(lab.qid)
    if (qi < 0).any():
        raise SystemExit("oracle labels name questions that are not in the train-pool cache")
    if str(cfg.bc.labels) == "oracle":     # the plan's recipe: the cheapest oracle path, one action per step
        d = replay(a, m, cr, qi, lab.budget.to_numpy(), [list(x) for x in lab.actions])
    else:                                  # "sets": every max-F1 within-budget path (same questions and budgets)
        draws = []
        for dr in sorted(lab.draw.unique()):
            x = lab[lab.draw == dr]
            b = np.full(len(a.qids), np.nan)
            b[qi[x.index]] = x.budget.to_numpy()
            if np.isnan(b).any():
                raise SystemExit(f"draw {dr} does not cover every train-pool question")
            draws.append(b)
        d = set_data(a, m, cr, draws)
    save_data(out_dir(cfg) / "bc_train.npz", d)
    names = action_names(a.k_choices, a.tiers)
    used = int((d.step == 0).sum())
    if d.target is None:     # share of tuples whose label is each action
        dist = {names[k]: float(v / len(d)) for k, v in zip(*np.unique(d.action, return_counts=True))}
    else:                    # share of states where each action is in the optimal set
        dist = {names[k]: float(d.target[:, k].mean()) for k in range(len(names))}
    info = {"labels": str(cfg.bc.labels), "episodes": int(len(lab)), "episodes_used": used,
            "episodes_best_f1_zero": int((lab.f1 <= 1e-9).sum()), "questions": int(lab.qid.nunique()),
            "tuples": int(len(d)), "tuples_per_episode": float(len(d) / used), "obs_dim": int(d.obs.shape[1]),
            "mean_set_size": None if d.target is None else float(d.target.sum(1).mean()),
            "actions": dist, "label_f1": float(lab.f1.mean()), "label_over": float(lab.over.mean()),
            "seconds": round(time.time() - t0, 1)}
    (out_dir(cfg) / "bc_train.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def val_setup(cfg):
    a = arrays(cfg, str(cfg.bc.val_split))
    m = load_mask(cfg, str(cfg.env.view))
    cr = c_ref(cfg)
    vd = set_data(a, m, cr, [np.full(len(a.qids), x * cr) for x in mults(cfg)])
    return a, m, cr, vd


def cmd_train(cfg, seeds=None) -> None:
    torch.set_num_threads(int(cfg.bc.threads))
    d = load_data(out_dir(cfg) / "bc_train.npz")
    va, vm, cr, vd = val_setup(cfg)
    ms = mults(cfg)
    save_run_config(cfg, out_dir(cfg))

    def validate(net):
        ev = evaluate(net, va, vm, cr, ms)
        acc = action_accuracy(net, vd)
        return {"auc": ev["auc"], "val_f1": [x["f1"] for x in ev["budgets"]],
                "val_cost": [x["cost"] for x in ev["budgets"]], "val_over": ev["over"], "val_acc": acc["acc"],
                "val_set_acc": acc["set_acc"]}

    for s in (seeds if seeds is not None else [int(x) for x in cfg.seeds.train]):
        t0 = time.time()
        print(f"seed {s}: {len(d):,} tuples, {len(va.qids)} validation questions x {len(ms)} budgets")
        net, hist, best = train(d, s, lr=float(cfg.bc.lr), batch=int(cfg.bc.batch), epochs=int(cfg.bc.epochs),
                                clip=float(cfg.bc.grad_clip), weight_decay=float(cfg.bc.weight_decay),
                                dropout=float(cfg.bc.dropout), set_loss=str(cfg.bc.set_loss),
                                patience=cfg.bc.get("patience"), validate=validate)
        ev = evaluate(net, va, vm, cr, ms)
        acc = action_accuracy(net, vd)
        torch.save({"state_dict": net.state_dict(), "obs_dim": int(d.obs.shape[1]), "seed": s, "best_epoch": best,
                    "val_auc": ev["auc"], "feature_names": va.meta.get("feature_names"),
                    "actions": action_names(va.k_choices, va.tiers)},
                   out_dir(cfg) / f"bc_seed{s}.pt")
        (out_dir(cfg) / f"history_seed{s}.json").write_text(json.dumps(
            {"seed": s, "best_epoch": best, "history": hist, "final": {"eval": ev, "accuracy": acc},
             "seconds": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
        print(f"seed {s}: best epoch {best}, val AUC {ev['auc']:.4f}, action acc {acc['acc']:.3f} "
              f"({time.time() - t0:.0f} s)")


def cmd_report(cfg) -> None:
    rep = repo_path(cfg.paths.reports)
    od = rep / "stage10"
    od.mkdir(parents=True, exist_ok=True)
    o = out_dir(cfg)
    info = json.loads((o / "bc_train.json").read_text(encoding="utf-8"))
    seeds = [int(x) for x in cfg.seeds.train]
    H = {s: json.loads((o / f"history_seed{s}.json").read_text(encoding="utf-8")) for s in seeds}
    va, vm, cr, vd = val_setup(cfg)
    ms = mults(cfg)
    from budgetrag.env import oracle
    orc = {"oracle": [], "masked oracle": []}
    for mlt in ms:
        orc["oracle"].append(float(oracle(va, mlt * cr)["f1"].mean()))
        orc["masked oracle"].append(float(oracle(va, mlt * cr, vm, respect_mask=True)["f1"].mean()))
    fixed = fixed_curves(va, cr, ms)
    best_fixed = max(fixed, key=lambda r: r["auc"])
    envelope = [max(r["f1"][j] for r in fixed) for j in range(len(ms))]
    bc_auc = np.array([H[s]["final"]["eval"]["auc"] for s in seeds])
    bc_f1 = np.array([[b["f1"] for b in H[s]["final"]["eval"]["budgets"]] for s in seeds])
    bc_cost = np.array([[b["cost"] for b in H[s]["final"]["eval"]["budgets"]] for s in seeds])
    bc_over = np.array([H[s]["final"]["eval"]["over"] for s in seeds])
    acc = {k: np.array([H[s]["final"]["accuracy"][k] for s in seeds]) for k in H[seeds[0]]["final"]["accuracy"]}
    a_or, a_mo, a_env = auc(ms, orc["oracle"]), auc(ms, orc["masked oracle"]), auc(ms, envelope)
    # masked oracle's own over-budget share on validation (the mask is a 95th-percentile estimate)
    mo_over = float(np.mean([oracle(va, mlt * cr, vm, respect_mask=True)["cost"] > mlt * cr * (1 + 1e-9)
                             for mlt in ms]))
    ck = torch.load(o / "bc_seed0.pt", map_location="cpu")
    net = ControllerNet(obs_dim=ck["obs_dim"])
    summary = {"c_ref": cr, "test_budgets": ms, "data": info,
               "bc": {"auc_mean": float(bc_auc.mean()), "auc_std": float(bc_auc.std(ddof=1)), "auc": bc_auc.tolist(),
                      "f1_mean": bc_f1.mean(0).tolist(), "cost_mean": bc_cost.mean(0).tolist(),
                      "over": bc_over.tolist(), "best_epochs": [H[s]["best_epoch"] for s in seeds],
                      "accuracy": {k: v.tolist() for k, v in acc.items()}},
               "oracle": {"f1": orc["oracle"], "auc": a_or}, "masked_oracle": {"f1": orc["masked oracle"], "auc": a_mo,
                                                                               "over": mo_over},
               "fixed": fixed, "best_fixed": best_fixed, "fixed_envelope": {"f1": envelope, "auc": a_env},
               "n_params": n_params(net)}
    checks = {
        "BC AUC above the best fixed strategy (B1-B3) on every seed": bool((bc_auc > best_fixed["auc"]).all()),
        "BC AUC below the oracle on every seed": bool((bc_auc < a_or).all()),
        "five checkpoints saved": all((o / f"bc_seed{s}.pt").exists() for s in seeds),
    }
    summary["checks"] = checks
    (od / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    for s in seeds:
        for h in H[s]["history"]:
            rows.append({"seed": s, **{k: v for k, v in h.items() if not isinstance(v, list)},
                         **{f"val_f1_{m:g}": f for m, f in zip(ms, h["val_f1"])}})
    pd.DataFrame(rows).to_csv(od / "learning_curves.csv", index=False)
    for s in seeds:
        shutil.copy(o / f"bc_seed{s}.pt", od / f"bc_seed{s}.pt")
    shutil.copy(o / "bc_train.json", od / "bc_train.json")

    def pm(x):
        return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}"
    L = ["# Stage 10 report: behaviour cloning", "",
         "## Data", "",
         f"- Labels: Stage 7 masked-oracle paths, {info['questions']:,} train-pool questions x "
         f"{int(cfg.env.oracle_budgets_per_q)} budgets B_0 ~ U{list(cfg.cost.train_budget)} x c_ref (seed "
         f"{int(cfg.env.oracle_seed)}) = {info['episodes']:,} episodes.",
         (f"- Set labels (`bc.labels: sets`): every within-budget path that the mask allows and that reaches the "
          f"best F1 counts, not only the oracle's cheapest one. The {info['episodes_best_f1_zero']:,} episodes whose "
          f"best F1 is 0 carry no signal (every action is equally good) and are left out, so "
          f"{info['episodes_used']:,} episodes give {info['tuples']:,} (observation, mask, optimal-action set) states "
          f"({info['tuples_per_episode']:.2f} per episode, every node on an optimal path; mean set size "
          f"{info['mean_set_size']:.2f}), {info['obs_dim']} features. Share of states where each action is optimal: "
          if info["labels"] == "sets" else
          f"- Replayed in the simulator: {info['tuples']:,} (observation, mask, action) tuples, "
          f"{info['tuples_per_episode']:.2f} per episode, {info['obs_dim']} features. Oracle actions: ")
         + ", ".join(f"{k} {v:.1%}" for k, v in info["actions"].items()) + ".",
         f"- Mean label F1 {info['label_f1']:.3f}.",
         "",
         "## Training", "",
         f"- ControllerNet ({summary['n_params']:,} parameters), {'loss -log P(optimal set)' if info['labels'] == 'sets' and cfg.bc.set_loss == 'any' else 'masked cross-entropy'}, dropout {cfg.bc.dropout} in the trunk, Adam lr {cfg.bc.lr}, batch "
         f"{cfg.bc.batch}, up to {cfg.bc.epochs} epochs (stopping after {cfg.bc.patience} without a better validation AUC), gradient clipping {cfg.bc.grad_clip}, seeds {seeds}, on CPU.",
         f"- Validation after every epoch: greedy episodes on `{cfg.bc.val_split}` ({len(va.qids)} questions) at the "
         f"{len(ms)} test budgets; the best-AUC epoch is kept. Best epochs: {summary['bc']['best_epochs']}.",
         "- AUC: area under F1 vs log2(B_0 / c_ref) over the test budgets, divided by the axis width "
         "(a budget-weighted mean F1; budgetrag.eval.curves).",
         "",
         "## Validation", "",
         "| Method | " + " | ".join(f"F1 @ {m:g}" for m in ms) + " | AUC |",
         "|---|" + "---|" * (len(ms) + 1)]
    L.append("| BC (mean of 5 seeds) | " + " | ".join(f"{x:.3f}" for x in bc_f1.mean(0)) + f" | **{pm(bc_auc)}** |")
    L.append("| Oracle | " + " | ".join(f"{x:.3f}" for x in orc["oracle"]) + f" | {a_or:.3f} |")
    L.append("| Masked oracle (the labels) | " + " | ".join(f"{x:.3f}" for x in orc["masked oracle"]) + f" | {a_mo:.3f} |")
    L.append(f"| Best fixed: {best_fixed['id']} {best_fixed['name']} | " + " | ".join(f"{x:.3f}" for x in best_fixed["f1"])
             + f" | {best_fixed['auc']:.3f} |")
    L.append("| Best of B1-B3 at each budget | " + " | ".join(f"{x:.3f}" for x in envelope) + f" | {a_env:.3f} |")
    above = [m for m, x, e in zip(ms, bc_f1.mean(0), envelope) if x > e]
    L += ["", f"Against the best of B1-B3 chosen separately at each budget (an envelope no single strategy reaches) "
          f"BC's AUC is {bc_auc.mean():.3f} vs {a_env:.3f}; BC is above it at budgets {above or 'none'}. The fixed "
          "strategies are scored on real cost only, with no action mask, while BC must obey the 95th-percentile "
          "mask (at B_0 = 1 the masked oracle itself only reaches "
          f"{orc['masked oracle'][ms.index(1.0)] if 1.0 in ms else float('nan'):.3f})."]
    L += ["", f"BC mean cost per budget (in c_ref): " + ", ".join(f"{m:g}: {c:.2f}" for m, c in zip(ms, bc_cost.mean(0))) + ".",
          "", "Per seed:", "", "| Seed | Best epoch | AUC | Optimal-set acc. | Action acc. | First-step acc. | Stop/continue acc. | Over budget |",
          "|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(seeds):
        L.append(f"| {s} | {H[s]['best_epoch']} | {bc_auc[i]:.4f} | {acc['set_acc'][i]:.3f} | {acc['acc'][i]:.3f} | {acc['acc_first'][i]:.3f} | "
                 f"{acc['stop_acc'][i]:.3f} | {bc_over[i]:.2%} |")
    L += ["", f"Optimal-set accuracy: the greedy action is one of the optimal actions, over every state on an optimal "
          f"path for every validation question at each test budget ({len(vd):,} states). Action accuracy is the "
          "plan's check: the greedy action equals the cheapest oracle's, on that oracle's own path "
          f"({int((vd.action >= 0).sum()):,} states); it is low because the oracle's choice among equally good "
          "actions depends on outcomes the policy cannot see.",
          f"Over budget: share of greedy episodes whose real cost exceeds B_0. The mask uses 95th-percentile cost "
          f"estimates, so this can be above 0; the masked oracle itself is over budget on {mo_over:.2%} of these episodes.",
          "", "All B1-B3 strategies (F1 = 0 when the path costs more than B_0):", "",
          "| Id | Strategy | " + " | ".join(f"F1 @ {m:g}" for m in ms) + " | AUC |", "|---|---|" + "---|" * (len(ms) + 1)]
    for r in sorted(fixed, key=lambda r: -r["auc"]):
        L.append(f"| {r['id']} | {r['name']} | " + " | ".join(f"{x:.3f}" for x in r["f1"]) + f" | {r['auc']:.3f} |")
    ab = rep / "stage10" / "label_ablation.json"
    if ab.exists():
        A = json.loads(ab.read_text(encoding="utf-8"))
        L += ["", "## Label and loss choice (seed 0, exploratory)", "", A["note"], "",
              "| Labels | Loss | Dropout | Weight decay | Epochs | Best epoch | Val AUC |", "|---|---|---|---|---|---|---|"]
        for r in A["runs"]:
            lr = f" (lr {r['lr']:g})" if "lr" in r else ""
            L.append(f"| {r['labels']} | {r['loss']}{lr} | {r['dropout']} | {r['weight_decay']} | {r['epochs']} | "
                     f"{r['best_epoch']} | {r['val_auc']:.3f} |")
    L += ["", "## Done-when checks", ""] + [f"- [{'x' if v else ' '}] {k}" for k, v in checks.items()]
    L += ["", "Outputs: reports/stage10/ (summary.json, learning_curves.csv, bc_train.json, bc_seed{0..4}.pt); "
          "the replayed dataset is data/stage10/bc_train.npz (not in git)."]
    (rep / "STAGE_10_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if not all(checks.values()):
        raise SystemExit("Stage 10 checks failed")


def main(argv: list[str]) -> None:
    cmds = {"data": cmd_data, "train": cmd_train, "report": cmd_report}
    if not argv or argv[0] not in cmds:
        raise SystemExit(__doc__)
    seeds = None
    rest = []
    for x in argv[1:]:
        if x.startswith("--seeds="):
            seeds = [int(s) for s in x.split("=", 1)[1].split(",")]
        else:
            rest.append(x)
    cfg = load_config(rest)
    if argv[0] == "train":
        cmd_train(cfg, seeds)
    else:
        cmds[argv[0]](cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
