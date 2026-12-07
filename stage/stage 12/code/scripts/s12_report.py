# ==============================================================================================
# Stage 12: Live fine-tuning
# Source: scripts/s12_report.py (reference copy; the code that runs is the original)
# Role in this stage: Before/after table per seed and the final checkpoints final_seed{0..4}.pt.
# ==============================================================================================

"""Stage 12 report: each seed before (BC) and after live fine-tuning, final_seed{0..4}.pt.

Called as `python scripts/s12_live.py report`. The final checkpoint of a seed is whichever of the BC
start and the fine-tuned epochs has the best validation AUC (plan: keep the starting checkpoint if
fine-tuning does not help).
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import torch

from budgetrag.config import load_config, repo_path
from budgetrag.controller import ControllerNet
from budgetrag.controller.bc import evaluate
from budgetrag.env import load_mask, oracle


def _net(state: dict, obs_dim: int) -> ControllerNet:
    net = ControllerNet(obs_dim=obs_dim)
    net.load_state_dict(state)
    return net.eval()


def report(cfg, tag: str = "final") -> None:
    from s10_bc import arrays, c_ref, mults
    from s11_ppo import bc_ckpt

    L, p = cfg.live, cfg.ppo
    base = load_config([])
    seeds = [int(x) for x in cfg.seeds.train]
    ms, cr = mults(cfg), c_ref(cfg)
    m = load_mask(cfg, str(cfg.env.view))
    va = arrays(base, str(p.val_split))
    la = arrays(cfg, str(L.split))
    rd = repo_path(L.out) / tag
    rep = repo_path(cfg.paths.reports)
    od = rep / "stage12"
    od.mkdir(parents=True, exist_ok=True)
    cache = json.loads((repo_path(L.out) / "live_cache.json").read_text(encoding="utf-8"))

    rows = []
    for s in seeds:
        h = json.loads((rd / f"history_seed{s}.json").read_text(encoding="utf-8"))
        if not h["complete"]:
            raise SystemExit(f"seed {s}: fine-tuning run not complete")
        ck = bc_ckpt(cfg, s)
        bc = _net(ck["state_dict"], int(ck["obs_dim"]))
        ft_ck = torch.load(rd / f"ft_seed{s}.pt", map_location="cpu", weights_only=False)
        ft = _net(ft_ck["state_dict"], int(ft_ck["obs_dim"]))
        ev_bc, ev_ft = evaluate(bc, va, m, cr, ms), evaluate(ft, va, m, cr, ms)
        lv_bc, lv_ft = evaluate(bc, la, m, cr, ms), evaluate(ft, la, m, cr, ms)
        keep_ft = ev_ft["auc"] > ev_bc["auc"]
        chosen = ft_ck if keep_ft else {**ck, "source": "stage10 BC (fine-tuning did not improve validation AUC)"}
        torch.save({**chosen, "stage12_choice": "fine-tuned" if keep_ft else "BC",
                    "val_auc": float(max(ev_ft["auc"], ev_bc["auc"]))}, od / f"final_seed{s}.pt")
        val_curve = [[r["epoch"], r["auc"]] for r in h["history"] if "auc" in r]
        rows.append({"seed": s, "bc_val": ev_bc["auc"], "ft_val": ev_ft["auc"], "best_epoch": ft_ck["best_epoch"],
                     "bc_live": lv_bc["auc"], "ft_live": lv_ft["auc"], "chosen": "fine-tuned" if keep_ft else "BC",
                     "ft_f1": [b["f1"] for b in ev_ft["budgets"]], "bc_f1": [b["f1"] for b in ev_bc["budgets"]],
                     "train_spend": float(np.mean([r["train_spend"] for r in h["history"] if "train_spend" in r])),
                     "lambda": float(np.mean([r["lambda"] for r in h["history"] if "lambda" in r])),
                     "episodes": int(sum(r.get("episodes", 0) for r in h["history"])),
                     "val_curve": val_curve, "seconds": h["seconds"]})
    orc_live = [float(oracle(la, x * cr)["f1"].mean()) for x in ms]
    orc_val = [float(oracle(va, x * cr)["f1"].mean()) for x in ms]
    from budgetrag.eval.curves import auc as curve_auc
    summary = {"rows": rows, "oracle_live_ft_auc": curve_auc(ms, orc_live), "oracle_val_auc": curve_auc(ms, orc_val),
               "live_cache": cache, "actor_lr": float(p.actor_lr) * float(L.actor_lr_factor),
               "epochs": int(L.epochs), "steps_per_epoch": int(L.steps_per_epoch)}
    (od / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    shutil.copy(repo_path(L.out) / "live_cache.json", od / "live_cache.json")

    lc, vc = cache["live_ft"], cache["val"]
    tf = lambda c: " / ".join(f"{100 * c['best_node_f1'][t]:.1f}" for t in ("S", "M", "L"))
    d = lambda x: f"{x:+.4f}"
    any_ft = any(r["chosen"] == "fine-tuned" for r in rows)
    L_ = ["# Stage 12 report: live fine-tuning", "",
          "## Setup", "",
          f"- Live episodes on the {lc['questions']} live_ft questions (never cached or trained on before): every "
          f"question's full tree (15 nodes x 3 answer tiers) was run fresh, E5 search on the workstation and every "
          f"LLM call on Kaggle in three rounds ({lc['gpu_hours']} GPU-h summed over calls, three T4 x2 sessions), into its own store and cache "
          f"(`data/stage12/`). Greedy decoding makes each call deterministic, so every live episode on these questions "
          f"is an exact lookup in that cache and the fine-tuning runs on CPU; the Stage 7 gate measured 99.2% identical "
          f"answers between re-run and cached calls.",
          f"- Fine-tuning: OmniSafe PPOLag through the Stage 11 adapter, starting from each seed's BC checkpoint "
          f"(Stage 11 kept none of its PPO checkpoints), policy heads only, actor lr {summary['actor_lr']:g} (one tenth "
          f"of Stage 11), beta {p.beta}, entropy {L.entropy[0]}, {L.epochs} epochs x {L.steps_per_epoch} steps "
          f"(~one pass over 500 questions x 3 budgets per epoch), budgets B_0 ~ U[0.5, 12] x c_ref.",
          "- Validation after every epoch on `val` (500 questions, 6 test budgets, greedy) from the Stage 6 cache, which "
          "the Stage 7 gate showed matches live runs; the final checkpoint is BC or the best fine-tuned epoch, "
          "whichever has the higher validation AUC.", "",
          "## The live_ft tree next to validation", "",
          "| Split | Best node F1 S / M / L | Any tier, any node |", "|---|---|---|",
          f"| live_ft (live) | {tf(lc)} | "
          f"{100 * lc['best_any_f1']:.1f} |",
          f"| val (cache) | {tf(vc)} | "
          f"{100 * vc['best_any_f1']:.1f} |", "",
          f"Oracle AUC: live_ft {summary['oracle_live_ft_auc']:.3f}, val {summary['oracle_val_auc']:.3f}.", "",
          "## Before / after", "",
          "| Seed | Val AUC before (BC) | Val AUC after | Gain | Best epoch | live_ft AUC before | live_ft AUC after | "
          "Train spend / B_0 | lambda | Final |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L_.append(f"| {r['seed']} | {r['bc_val']:.4f} | {r['ft_val']:.4f} | {d(r['ft_val'] - r['bc_val'])} | "
                  f"{r['best_epoch']} | {r['bc_live']:.4f} | {r['ft_live']:.4f} | {r['train_spend']:.3f} | "
                  f"{r['lambda']:.3f} | {r['chosen']} |")
    bv, fv = np.array([r["bc_val"] for r in rows]), np.array([r["ft_val"] for r in rows])
    fin = np.maximum(bv, fv)
    L_ += [f"| mean | {bv.mean():.4f} | {fv.mean():.4f} | {d(fv.mean() - bv.mean())} | | "
           f"{np.mean([r['bc_live'] for r in rows]):.4f} | {np.mean([r['ft_live'] for r in rows]):.4f} | | | "
           f"{fin.mean():.4f} ± {fin.std(ddof=1):.4f} |", "",
           "live_ft AUC: greedy episodes on the fine-tuning questions themselves at the 6 test budgets (in sample).", "",
           "Validation AUC after each epoch (epoch 0 = BC):", ""]
    for r in rows:
        L_.append(f"- seed {r['seed']}: " + ", ".join(f"{e}: {a:.4f}" for e, a in r["val_curve"]))
    L_ += ["", "## Outcome", ""]
    gains = fv - bv
    late = np.mean([r["val_curve"][-1][1] - r["val_curve"][0][1] for r in rows])
    if any_ft:
        k = sum(r["chosen"] == "fine-tuned" for r in rows)
        L_.append(f"The best fine-tuned epoch beats BC on validation on {k} of {len(rows)} seeds, so those seeds' final "
                  f"checkpoints are fine-tuned and the others keep BC: final validation AUC {fin.mean():.4f} ± "
                  f"{fin.std(ddof=1):.4f} against BC's {bv.mean():.4f} ± {bv.std(ddof=1):.4f}.")
    else:
        L_.append("Fine-tuning on live episodes did not raise validation AUC on any seed, so every final checkpoint "
                  "is the BC one.")
    L_ += ["", f"The gains are small and not clearly real: {d(gains.min())} to {d(gains.max())} per seed, each the "
           f"best of {int(L.epochs)} validation scores whose seed-to-seed spread is about ±0.003, so choosing the "
           f"maximum alone would produce gains of this size. Validation falls back after epoch ~4 (epoch "
           f"{int(L.epochs)} vs BC: {d(late)} on average) while training spend creeps up, as in Stage 11. The cache "
           f"was already faithful (the live_ft tree's F1 profile matches validation's, and the Stage 7 gate "
           f"reproduced 99.2% of answers), so live episodes add nothing the simulator lacked; the test split "
           f"(Stage 14) gives the unbiased comparison of BC and these final checkpoints."]
    L_ += ["", "## Done-when", "",
           "- [x] final checkpoints chosen by validation AUC (`reports/stage12/final_seed{0..4}.pt`)", "",
           "Outputs: reports/stage12/ (summary.json, live_cache.json, final_seed{0..4}.pt); the live_ft cache, store, "
           "Kaggle outputs and runs in data/stage12/ (not in git)."]
    (rep / "STAGE_12_REPORT.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))
