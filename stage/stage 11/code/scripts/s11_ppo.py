# ====================================================================================================
# Stage 11: PPO-Lagrangian in the simulator
# Source: scripts/s11_ppo.py (reference copy; the code that runs is the original)
# Role in this stage: Tuning runs, 5 seeds from the BC checkpoints, validation every 50 epochs, report.
# ====================================================================================================

"""Stage 11: PPO-Lagrangian in the simulator (OmniSafe PPOLag), starting from the BC checkpoints.

    python scripts/s11_ppo.py run --seed=0 --tag=tune_b0.8_lr1e-4 ppo.beta=0.8 ppo.actor_lr=1e-4
    python scripts/s11_ppo.py run --seed=3 --tag=final           # with the chosen ppo.* values
    python scripts/s11_ppo.py report                             # reports/STAGE_11_REPORT.md, reports/stage11/

Each run writes data/stage11/<tag>/ppo_seed{s}.pt (best validation AUC, same format as the BC
checkpoints) and history_seed{s}.json (per-epoch training statistics and the validation rows).
Validation: greedy episodes for every validation question at each test budget, every
ppo.eval_every epochs; AUC as in budgetrag.eval.curves.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.controller import ControllerNet  # noqa: E402
from budgetrag.controller.bc import evaluate  # noqa: E402
from budgetrag.controller.ppo_lag import run  # noqa: E402
from budgetrag.env import action_names, load_mask, oracle  # noqa: E402
from budgetrag.eval.curves import auc, fixed_curves  # noqa: E402
from s10_bc import arrays, c_ref, mults  # noqa: E402


def out_dir(cfg, tag: str) -> Path:
    d = repo_path(cfg.ppo.out) / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def bc_ckpt(cfg, seed: int) -> dict:
    return torch.load(repo_path(cfg.ppo.bc_dir) / f"bc_seed{seed}.pt", map_location="cpu", weights_only=False)


def tune_tag(beta: float, lr: float) -> str:
    return f"tune_b{beta:g}_lr{lr:g}"


def cmd_run(cfg, seed: int, tag: str) -> None:
    p = cfg.ppo
    torch.set_num_threads(int(p.threads))
    a = arrays(cfg, "train_pool")
    va = arrays(cfg, str(p.val_split))
    m = load_mask(cfg, str(cfg.env.view))
    cr = c_ref(cfg)
    ms = mults(cfg)
    od = out_dir(cfg, tag)
    save_run_config(cfg, od)
    ck = bc_ckpt(cfg, seed)
    logf = open(od / f"log_seed{seed}.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    def validate(net):
        ev = evaluate(net, va, m, cr, ms)
        return {"auc": ev["auc"], "val_f1": [x["f1"] for x in ev["budgets"]],
                "val_cost": [x["cost"] for x in ev["budgets"]], "val_over": ev["over"],
                "val_steps": [x["steps"] for x in ev["budgets"]], "val_tiers": [x["tiers"] for x in ev["budgets"]]}

    log(f"seed {seed} tag {tag}: {p.algo} beta {p.beta} actor lr {p.actor_lr} critic lr {p.critic_lr}, "
        f"{p.epochs} epochs x {p.steps_per_epoch} steps ({p.num_envs} envs), BC val AUC {ck['val_auc']:.4f}")
    def save(net, best_epoch, ev):
        torch.save({"state_dict": net.state_dict(), "obs_dim": int(ck["obs_dim"]), "seed": seed,
                    "best_epoch": best_epoch, "val_auc": ev["auc"], "bc_val_auc": float(ck["val_auc"]),
                    "beta": float(p.beta), "actor_lr": float(p.actor_lr), "algo": str(p.algo),
                    "train_trunk": bool(p.train_trunk), "feature_names": ck.get("feature_names"),
                    "actions": action_names(va.k_choices, va.tiers)}, od / f"ppo_seed{seed}.pt")

    def dump(hist, final=None, best_epoch=None, seconds=None):
        settings = {k: (list(v) if hasattr(v, "__len__") and not isinstance(v, str) else v) for k, v in p.items()}
        (od / f"history_seed{seed}.json").write_text(json.dumps(
            {"seed": seed, "tag": tag, "settings": settings, "bc_val_auc": float(ck["val_auc"]),
             "best_epoch": best_epoch, "seconds": seconds, "complete": final is not None, "final": final,
             "history": hist}, indent=1, default=float), encoding="utf-8")

    net, hist, info = run(
        a, m, cr, ck["state_dict"], seed, algo=str(p.algo), beta=float(p.beta), actor_lr=float(p.actor_lr),
        critic_lr=float(p.critic_lr), num_envs=int(p.num_envs), steps_per_epoch=int(p.steps_per_epoch),
        epochs=int(p.epochs), update_iters=int(p.update_iters), batch=int(p.batch), clip=float(p.clip),
        gamma=float(p.gamma), lam=float(p.gae_lambda), entropy=tuple(float(x) for x in p.entropy),
        critic_warmup=int(p.critic_warmup), max_grad_norm=float(p.max_grad_norm), eval_every=int(p.eval_every),
        validate=validate, train_range=tuple(float(x) for x in cfg.cost.train_budget), threads=int(p.threads),
        train_trunk=bool(p.train_trunk), obs_noise=float(p.obs_noise), log_dir=str(od / "omnisafe"), log=log,
        on_best=save, on_eval=dump)
    ev = evaluate(net, va, m, cr, ms)
    save(net, info["best_epoch"], ev)
    dump(hist, ev, info["best_epoch"], info["seconds"])
    log(f"seed {seed}: best epoch {info['best_epoch']}, val AUC {ev['auc']:.4f} (BC {ck['val_auc']:.4f}), "
        f"{info['seconds']:.0f} s")
    logf.close()


DIAG = {"diag_A": "whole network, lr 1e-4 (plan settings)", "diag_B_warm20": "whole network, lr 1e-4, 20-epoch critic warm-up",
        "diag_C_lr3e-5": "whole network, lr 3e-5", "diag_D_ent0": "whole network, lr 1e-4, no entropy bonus",
        "diag_E_heads": "policy heads only, lr 1e-4", "diag_F_heads_lr3e-4": "policy heads only, lr 3e-4",
        "diag_G_noise0.5": "whole network, lr 1e-4, feature noise 0.5", "diag_H_noise1": "whole network, lr 1e-4, feature noise 1.0"}


def parse_log(f: Path) -> dict:
    """Validation rows of a run log (s11_ppo.py run writes one line per validation)."""
    import re
    txt = f.read_text(encoding="utf-8")
    head = re.search(r"beta ([0-9.]+) actor lr ([0-9.e-]+).*BC val AUC ([0-9.]+)", txt)
    rows = [(int(e), float(sp), float(lm), float(v)) for e, sp, lm, v in re.findall(
        r"epoch +(\d+): train F1 [0-9.]+ spend ([0-9.]+) over [0-9.]+ lambda ([0-9.]+) entropy [0-9.]+ \| val AUC ([0-9.]+)", txt)]
    best = max(rows, key=lambda r: r[3])
    return {"beta": float(head.group(1)), "lr": float(head.group(2)), "bc_auc": float(head.group(3)),
            "last_epoch": rows[-1][0], "best_epoch": best[0], "best_auc": best[3], "last_auc": rows[-1][3],
            "spend": rows[-1][1], "lambda": rows[-1][2], "val": [[r[0], r[3]] for r in rows]}


def load_net(path: Path) -> ControllerNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ControllerNet(obs_dim=ck["obs_dim"])
    net.load_state_dict(ck["state_dict"])
    return net.eval()


def load_hist(cfg, tag: str, seed: int) -> dict | None:
    f = repo_path(cfg.ppo.out) / tag / f"history_seed{seed}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def cmd_report(cfg) -> None:
    p = cfg.ppo
    rep = repo_path(cfg.paths.reports)
    od = rep / "stage11"
    od.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in cfg.seeds.train]
    ms = mults(cfg)
    va = arrays(cfg, str(p.val_split))
    vm = load_mask(cfg, str(cfg.env.view))
    cr = c_ref(cfg)
    s10 = json.loads((rep / "stage10" / "summary.json").read_text(encoding="utf-8"))

    # tuning (seed 0) and the 150-epoch diagnostics, read from the run logs (the full-length tuning runs
    # were stopped at about epoch 1,250 of 1,400 when the session that ran them ended; the logs hold every
    # validation)
    tune = [dict(parse_log(f), tag=f.parent.name) for f in sorted(repo_path(p.out).glob("tune_*/log_seed0.txt"))]
    diag = [dict(parse_log(f), tag=f.parent.name, what=DIAG.get(f.parent.name, ""))
            for f in sorted(repo_path(p.out).glob("diag_*/log_seed0.txt"))]

    H = {s: load_hist(cfg, "final", s) for s in seeds}
    missing = [s for s, h in H.items() if h is None]
    if missing:
        raise SystemExit(f"final runs missing for seeds {missing}")
    ppo_auc = np.array([H[s]["final"]["auc"] for s in seeds])
    bc_auc = np.array([H[s]["bc_val_auc"] for s in seeds])
    ppo_f1 = np.array([[b["f1"] for b in H[s]["final"]["budgets"]] for s in seeds])
    ppo_cost = np.array([[b["cost"] for b in H[s]["final"]["budgets"]] for s in seeds])
    ppo_over = np.array([H[s]["final"]["over"] for s in seeds])
    # average training spend (share of B_0) over the last 10% of epochs, and per-budget validation spend
    tail = {s: [r for r in H[s]["history"] if "train_spend" in r] for s in seeds}
    tail = {s: v[-max(1, len(v) // 10):] for s, v in tail.items()}
    spend = np.array([np.mean([r["train_spend"] for r in tail[s]]) for s in seeds])
    lam = np.array([np.mean([r["lambda"] for r in tail[s]]) for s in seeds])
    val_spend = np.array([np.mean(np.array([b["cost"] for b in H[s]["final"]["budgets"]]) / np.array(ms)) for s in seeds])
    beta = float(H[seeds[0]]["settings"]["beta"])
    checks = {
        "PPO validation AUC >= BC's on every seed": bool((ppo_auc >= bc_auc - 1e-12).all()),
        f"average training spend (share of B_0, last 10% of epochs) <= beta = {beta:g} on every seed": bool((spend <= beta + 1e-9).all()),
        "five checkpoints saved": all((repo_path(p.out) / "final" / f"ppo_seed{s}.pt").exists() for s in seeds),
    }
    orc = [float(oracle(va, x * cr)["f1"].mean()) for x in ms]
    morc = [float(oracle(va, x * cr, vm, respect_mask=True)["f1"].mean()) for x in ms]
    fixed = fixed_curves(va, cr, ms)
    best_fixed = max(fixed, key=lambda r: r["auc"])
    env = [max(r["f1"][j] for r in fixed) for j in range(len(ms))]
    bc_f1 = np.array(s10["bc"]["f1_mean"])
    # memorisation check: greedy AUC on the training questions vs on validation, BC and PPO
    tr = arrays(cfg, "train_pool")
    mem = []
    for s_ in seeds:
        nb, npo = load_net(repo_path(p.bc_dir) / f"bc_seed{s_}.pt"), load_net(repo_path(p.out) / "final" / f"ppo_seed{s_}.pt")
        mem.append({"seed": s_, "bc_train_auc": evaluate(nb, tr, vm, cr, ms)["auc"], "ppo_train_auc": evaluate(npo, tr, vm, cr, ms)["auc"]})
    summary = {"test_budgets": ms, "beta": beta, "tuning": tune, "diagnostics": diag, "memorisation": mem,
               "ppo": {"auc": ppo_auc.tolist(), "auc_mean": float(ppo_auc.mean()), "auc_std": float(ppo_auc.std(ddof=1)),
                       "f1_mean": ppo_f1.mean(0).tolist(), "cost_mean": ppo_cost.mean(0).tolist(),
                       "over": ppo_over.tolist(), "best_epochs": [H[s]["best_epoch"] for s in seeds],
                       "train_spend": spend.tolist(), "lambda": lam.tolist(), "val_spend": val_spend.tolist(),
                       "seconds": [H[s]["seconds"] for s in seeds]},
               "bc": {"auc": bc_auc.tolist(), "f1_mean": bc_f1.tolist()},
               "oracle": {"f1": orc, "auc": auc(ms, orc)}, "masked_oracle": {"f1": morc, "auc": auc(ms, morc)},
               "best_fixed": best_fixed, "fixed_envelope": {"f1": env, "auc": auc(ms, env)}, "checks": checks}
    (od / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    for s in seeds:
        for h in H[s]["history"]:
            r = {"seed": s, **{k: v for k, v in h.items() if not isinstance(v, list)}}
            if "val_f1" in h:
                r.update({f"val_f1_{x:g}": f for x, f in zip(ms, h["val_f1"])})
            rows.append(r)
    pd.DataFrame(rows).to_csv(od / "training_curves.csv", index=False)
    for s in seeds:
        shutil.copy(repo_path(p.out) / "final" / f"ppo_seed{s}.pt", od / f"ppo_seed{s}.pt")

    def pm(x):
        return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}"
    st = H[seeds[0]]["settings"]
    eps = float(np.mean([np.mean([r["episodes"] for r in H[s]["history"] if "episodes" in r]) for s in seeds]))
    L = ["# Stage 11 report: PPO-Lagrangian in the simulator", "",
         "## Setup", "",
         f"- OmniSafe 0.5 `{st['algo']}` with its rollout, GAE, clipped loss, critic and Lagrange updates; the simulator "
         "is registered as an OmniSafe environment (`controller/omnisafe_env.py`), reward = F1 at the answer, cost = "
         "c_t / B_0 per step, so an episode's cost is the share of its budget spent and the cost limit is beta.",
         "- Policy adapter (`controller/ppo_lag.py`): the BC ControllerNet of the same seed is the actor; the 5-bit mask "
         "travels in the observation and is applied before sampling; actions are one-hot (OmniSafe handles only Box "
         "spaces). The reward and cost critics are copies of the BC network read through its value heads.",
         f"- The actor updates {'the whole network' if st.get('train_trunk', True) else 'only its policy heads (stop, K, tier; the BC trunk stays fixed)'}. "
         f"beta {beta:g}, actor lr {st['actor_lr']:g}, critic lr {st['critic_lr']:g}, {st['num_envs']} parallel episodes, "
         f"{st['steps_per_epoch']:,} steps per epoch (~{eps:,.0f} episodes), {st['epochs']} epochs "
         f"(~{eps * int(st['epochs']) / 1e6:.1f}M episodes), {st['update_iters']} update passes, minibatch {st['batch']}, "
         f"clip {st['clip']}, gamma {st['gamma']}, GAE lambda {st['gae_lambda']}, entropy coefficient "
         f"{st['entropy'][0]:g} -> {st['entropy'][1]:g} (linear), critic warm-up {st['critic_warmup']} epochs, "
         f"B_0 ~ U{list(cfg.cost.train_budget)} x c_ref on the train pool.",
         f"- Validation every {st['eval_every']} epochs: greedy episodes on `{p.val_split}` ({len(va.qids)} questions) at "
         f"the {len(ms)} test budgets; the best-AUC epoch is kept (the BC starting point, epoch 0, is not a candidate).",
         ""]
    if tune:
        L += ["## Tuning (seed 0, validation)", "",
              "| Run | beta | Actor lr | Epochs reached | Best epoch | Best val AUC (BC) | Last spend / B_0 | Last lambda |",
              "|---|---|---|---|---|---|---|---|"]
        for t in tune:
            L.append(f"| {t['tag']} | {t['beta']:g} | {t['lr']:g} | {t['last_epoch']} | {t['best_epoch']} | "
                     f"{t['best_auc']:.4f} ({t['bc_auc']:.4f}) | {t['spend']:.3f} | {t['lambda']:.3f} |")
        L += ["", "These full-length runs (policy heads only, entropy 0.01 -> 0.001 over 1,400 epochs) were stopped at "
              "the epoch shown when the session running them ended; every validation up to then is in the logs. The "
              "three beta values give identical runs: average spend stays near half the budget, far below every "
              "beta, so the multiplier stays at 0 and the constraint never acts. Chosen: actor lr "
              f"{st['actor_lr']:g} (beta {beta:g}, the plan's value, since beta has no effect).", ""]
    if diag:
        L += ["## Diagnostics (seed 0, 150 epochs, validation every 10)", "",
              "| Run | Change | Best epoch | Best val AUC (BC 0.4348) | Val AUC at 150 |", "|---|---|---|---|---|"]
        for d in diag:
            L.append(f"| {d['tag']} | {d['what']} | {d['best_epoch']} | {d['best_auc']:.4f} | {d['last_auc']:.4f} |")
        L += ["", "In these short runs the entropy coefficient falls 0.01 -> 0.001 over 150 epochs instead of 1,400.",
              ""]
    L += ["## Validation", "", "| Method | " + " | ".join(f"F1 @ {x:g}" for x in ms) + " | AUC |",
          "|---|" + "---|" * (len(ms) + 1),
          "| PPO-Lagrangian (5 seeds) | " + " | ".join(f"{x:.3f}" for x in ppo_f1.mean(0)) + f" | **{pm(ppo_auc)}** |",
          "| BC (Stage 10) | " + " | ".join(f"{x:.3f}" for x in bc_f1) + f" | {pm(bc_auc)} |",
          "| Oracle | " + " | ".join(f"{x:.3f}" for x in orc) + f" | {auc(ms, orc):.3f} |",
          "| Masked oracle | " + " | ".join(f"{x:.3f}" for x in morc) + f" | {auc(ms, morc):.3f} |",
          f"| Best fixed: {best_fixed['id']} {best_fixed['name']} | " + " | ".join(f"{x:.3f}" for x in best_fixed["f1"])
          + f" | {best_fixed['auc']:.3f} |",
          "| Best of B1-B3 at each budget | " + " | ".join(f"{x:.3f}" for x in env) + f" | {auc(ms, env):.3f} |",
          "", "PPO mean cost per budget (in c_ref): " + ", ".join(f"{x:g}: {c:.2f}" for x, c in zip(ms, ppo_cost.mean(0))) + ".",
          "", "| Seed | Best epoch | BC AUC | PPO AUC | Gain | Train spend / B_0 | lambda | Val spend / B_0 | Over budget | Minutes |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(seeds):
        L.append(f"| {s} | {H[s]['best_epoch']} | {bc_auc[i]:.4f} | {ppo_auc[i]:.4f} | {ppo_auc[i] - bc_auc[i]:+.4f} | "
                 f"{spend[i]:.3f} | {lam[i]:.3f} | {val_spend[i]:.3f} | {ppo_over[i]:.2%} | {H[s]['seconds'] / 60:.0f} |")
    L += ["", "Train spend / B_0 and lambda: means over the last 10% of epochs (the quantity the Lagrangian constrains). "
          "Val spend / B_0: the greedy policy's mean cost / B_0 averaged over the test budgets. Over budget: share of "
          "greedy validation episodes whose real cost exceeds B_0 (the mask uses 95th-percentile cost estimates).",
          "", "## Memorisation check", "",
          "Greedy AUC at the test budgets on the 5,000 training questions vs the validation questions:", "",
          "| Seed | BC train | PPO train | BC val | PPO val |", "|---|---|---|---|---|"] + [
          f"| {m_['seed']} | {m_['bc_train_auc']:.4f} | {m_['ppo_train_auc']:.4f} | {bc_auc[i]:.4f} | {ppo_auc[i]:.4f} |"
          for i, m_ in enumerate(mem)] + [
          "", "The cache gives every question the same outcome on every visit, and the 82 features identify the "
          "question, so on-policy RL over ~1,000 episodes per training question learns which action pays off for "
          "each training question rather than a rule that transfers.",
          "", "## Done-when checks", ""] + [f"- [{'x' if v else ' '}] {k}" for k, v in checks.items()]
    if not all(checks.values()):
        gains = ppo_auc - bc_auc
        L += ["", "## Outcome: negative result", "",
              f"PPO-Lagrangian does not improve on behaviour cloning out of sample: the validation AUC changes by "
              f"{min(gains):+.4f} to {max(gains):+.4f} across seeds (mean {np.mean(gains):+.4f}), within seed noise, "
              f"while the training-question AUC rises on every seed. The budget constraint never binds (spend ~half of "
              f"B_0, lambda = 0), so beta has no effect. The BC controller (Stage 10) is carried forward as the "
              f"controller for the later stages; the PPO checkpoints are kept for comparison."]
    L += ["", "Outputs: reports/stage11/ (summary.json, training_curves.csv, ppo_seed{0..4}.pt); OmniSafe "
          "logs and all runs in data/stage11/ (not in git)."]
    (rep / "STAGE_11_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if not all(checks.values()):
        print("NOTE: not every Stage 11 check passes (recorded as a negative result in the report)")


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("run", "report"):
        raise SystemExit(__doc__)
    seed, tag, rest = 0, "final", []
    for x in argv[1:]:
        if x.startswith("--seed="):
            seed = int(x.split("=", 1)[1])
        elif x.startswith("--tag="):
            tag = x.split("=", 1)[1]
        else:
            rest.append(x)
    cfg = load_config(rest)
    t0 = time.time()
    if argv[0] == "run":
        cmd_run(cfg, seed, tag)
    else:
        cmd_report(cfg)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
