# =======================================================================================
# Stage 13: Baselines
# Source: scripts/s13_report.py (reference copy; the code that runs is the original)
# Role in this stage: Merges every method into results.csv and writes STAGE_13_REPORT.md.
# =======================================================================================

"""Stage 13 report: every baseline's result row on validation, in our method's format.

Called as `python scripts/s13_baselines.py report`. Reads data/stage13/val_episodes.parquet
(cache baselines, ours, oracle), the B9/B10 checkpoints and, when present, the Search-R1
trajectories (scripts/s13_agents.py finish). Writes reports/STAGE_13_REPORT.md and
reports/stage13/ (results.csv, summary.json, val_episodes.parquet, routellm_mf.pt, b9/b10 checkpoints).
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from budgetrag.baselines import curve
from budgetrag.config import repo_path

# Search-R1 (arXiv 2503.09516v5): Table 2 (PPO, verbatim); GRPO from its PPO-vs-GRPO table (not checked verbatim)
PUBLISHED = {("R7P", "nq"): 0.480, ("R7P", "hotpotqa"): 0.433, ("R3P", "nq"): 0.406, ("R3P", "hotpotqa"): 0.284,
             ("R7G", "nq"): 0.395, ("R7G", "hotpotqa"): 0.326, ("R3G", "nq"): 0.421, ("R3G", "hotpotqa"): 0.297}
AGENT_NAME = {"R3P": "3B PPO", "R3G": "3B GRPO", "R7P": "7B PPO", "R7G": "7B GRPO"}
ORDER = ["oracle", "ours", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "B11", "B12"]


def agent_rows(cfg, mults) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    p = repo_path(cfg.agents.searchr1.work) / "trajectories.parquet"
    if not p.exists():
        return None, None
    t = pd.read_parquet(p)
    v = t[t.split == "val"]
    parts = []
    for ag, d in v.groupby("agent"):
        for m in mults:
            over = d.cost_cref.to_numpy() > m * (1 + 1e-9)
            base = {"qid": d.qid.to_numpy(), "mult": float(m), "em": d.em.to_numpy(), "cost": d.cost_cref.to_numpy(),
                    "over": over, "depth": d.searches.to_numpy(), "tier": ag, "id": "B12", "family": "agent", "seed": 0}
            parts.append(pd.DataFrame({**base, "f1": d.f1.to_numpy(), "method": f"B12 Search-R1 {AGENT_NAME[ag]} (as run)"}))
            parts.append(pd.DataFrame({**base, "f1": np.where(over, 0.0, d.f1.to_numpy()),
                                       "method": f"B12 Search-R1 {AGENT_NAME[ag]} (hard budget)"}))
    return pd.concat(parts, ignore_index=True), t


def report(cfg) -> None:
    import torch
    from s10_bc import mults as get_mults
    from s13_baselines import ours_frames, out_dir
    ms = get_mults(cfg)
    od = out_dir(cfg)
    rep = repo_path(cfg.paths.reports)
    ro = rep / "stage13"
    ro.mkdir(parents=True, exist_ok=True)
    info = json.loads((od / "cache_baselines.json").read_text(encoding="utf-8"))
    ep = pd.read_parquet(od / "val_episodes.parquet")
    ep = pd.concat([ep] + ours_frames(cfg), ignore_index=True)
    ag, traj = agent_rows(cfg, ms)
    if ag is not None:
        ep = pd.concat([ep, ag], ignore_index=True)
    ep.to_parquet(ro / "val_episodes.parquet", index=False)

    rows, summ = [], {}
    for (method, mid, fam), d in ep.groupby(["method", "id", "family"], sort=False):
        per_seed = [curve(x) for _, x in d.groupby("seed")]
        c = curve(d.groupby(["seed", "mult"], as_index=False).mean(numeric_only=True).rename(columns={}))
        c = {k: [float(np.mean([p[k][j] for p in per_seed])) for j in range(len(ms))] for k in ("f1", "em", "cost", "over", "depth")}
        aucs = [p["auc"] for p in per_seed]
        summ[method] = {"id": mid, "family": fam, "auc": float(np.mean(aucs)),
                        "auc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None, "seeds": len(aucs), **c}
        for j, m in enumerate(ms):
            rows.append({"method": method, "id": mid, "family": fam, "mult": m, "f1": c["f1"][j], "em": c["em"][j],
                         "cost": c["cost"][j], "over": c["over"][j], "auc": float(np.mean(aucs))})
    pd.DataFrame(rows).to_csv(ro / "results.csv", index=False)
    for f in ["routellm_mf.pt", "fixed_node.json"]:
        shutil.copy(od / f, ro / f)
    for f in (od / "ours").glob("*_seed*.pt"):
        shutil.copy(f, ro / f.name)

    def fmt_auc(s):
        return f"{s['auc']:.4f}" + (f" ± {s['auc_std']:.4f}" if s["auc_std"] is not None else "")

    def key(name):
        s = summ[name]
        return (ORDER.index(s["id"]) if s["id"] in ORDER else 99, s["family"] == "fixed strategy", -s["auc"])

    main = [n for n in sorted(summ, key=key) if summ[n]["family"] != "fixed strategy"]
    ours = summ["Ours (Stage 12 final)"]
    L = ["# Stage 13 report: baselines", "",
         "## Setup", "",
         "- Every method gives one row per (validation question, test budget) in the same format as our method "
         "(qid, B_0 / c_ref, F1, EM, cost in c_ref, over budget, depth, tier); a method's result row is F1, EM, mean "
         "cost and over-budget share at each test budget and the AUC (`budgetrag.baselines.run`).",
         "- Cache baselines (B1-B11) are policies run by the simulator's rollout under the same hard-budget action mask, "
         "prices and F1 as the controller. One budget-fallback rule for every rule-based baseline: when the action it "
         "wants is masked it answers now, with its intended tier if affordable, else the largest affordable smaller "
         "tier. B7's cascade adds its extra tier calls from the same cache arrays (the simulator ends an episode at the "
         "first answer).",
         "- Knobs (K, tier, thresholds, router alpha) are chosen separately at each test budget by training-pool F1 "
         "(5,000 questions), then run once on validation. B5 and B7 sweep 20 threshold values (B7: 20 x 20 for S and M).",
         f"- Fixed node for B6, B7, B10: the B1-B3 strategy with the best training-pool AUC, "
         f"{info['fixed_node']['strategy']} (path `{info['fixed_node']['path']}`).",
         "- Ours = the Stage 12 final checkpoints (5 seeds). B9 / B10 = our training code (Stage 10 set labels, BC, same "
         "settings) with the action mask restricted (`budgetrag.baselines.restrict`), 5 seeds each.", "",
         "## Validation results", "",
         "| Id | Method | AUC | " + " | ".join(f"F1 @ {m:g}" for m in ms) + " | Cost @ " + "/".join(f"{m:g}" for m in ms)
         + " (c_ref) | Max over |", "|---|---|---|" + "---|" * len(ms) + "---|---|"]
    for n in main:
        s = summ[n]
        L.append(f"| {s['id']} | {n} | {fmt_auc(s)} | " + " | ".join(f"{x:.3f}" for x in s["f1"]) + " | "
                 + " / ".join(f"{x:.2f}" for x in s["cost"]) + f" | {max(s['over']):.3f} |")
    L += ["", "AUC: area under F1 vs log2(B_0 / c_ref) over the 6 test budgets, divided by the axis width. ± = std over "
          "5 seeds. Max over: the largest share of episodes whose real cost exceeds B_0 (the mask uses 95th-percentile "
          "estimates).", "",
          "All fixed strategies (B1-B3), run in the simulator with the fallback rule:", "",
          "| Id | Strategy | AUC | " + " | ".join(f"F1 @ {m:g}" for m in ms) + " |", "|---|---|---|" + "---|" * len(ms)]
    for n in sorted([n for n in summ if summ[n]["family"] == "fixed strategy"], key=lambda n: -summ[n]["auc"]):
        s = summ[n]
        L.append(f"| {s['id']} | {n} | {s['auc']:.4f} | " + " | ".join(f"{x:.3f}" for x in s["f1"]) + " |")
    L += ["", "## Knobs chosen on the training pool", ""]
    for b, ch in info["choices"].items():
        L.append(f"- {b}: " + "; ".join(f"{float(m):g}: {c['config']}" for m, c in ch.items()))
    r = info["routellm"]
    shares = r["val_tier_share_by_alpha"]
    L += ["", "## Notes per baseline", "",
          f"- B4: Adaptive-RAG classes on validation map to depths {info['B4_val_depths']} (0 = no retrieval, "
          "1 = single-step, 3 = multi-step).",
          f"- B6 (RouteLLM mf): {r['battles']:,} battles from the training pool at the fixed node (preferred tier = "
          f"cheapest reaching the best F1), trained with RouteLLM's own training loop and settings; held-out battle "
          f"accuracy {r['held_out_acc']:.3f}. Validation tier shares (S/M/L) at alpha 0.025: {shares[min(shares)]}, at "
          f"0.975: {shares[max(shares)]}. On every budget the training pool picks the smallest alpha, i.e. always L "
          "(the router adds nothing over B2's 1-step K=5 L), so B8 equals B4.",
          "- B11: P(answer) of the random policy set by bisection so its mean validation cost matches ours at each "
          "budget: " + "; ".join(f"{float(m):g}: P {v['p_answer']:.3f}, cost {v['cost']:.2f} vs {v['target_cost']:.2f}"
                                  for m, v in info["B11"].items())
          + ". At 0.5, 1 and 12 even never answering early (P = 0) spends less than ours, so cost is matched as "
            "closely as the random policy can.", "",
          f"B5 sweep (K = {info['B5_sweep']['K']}, tier {info['B5_sweep']['tier']}, B_0 = {info['B5_sweep']['mult']:g} "
          "c_ref):", "", "| tau | F1 | cost | depth |", "|---|---|---|---|"]
    for x in info["B5_sweep"]["rows"]:
        L.append(f"| {x['tau']:.3f} | {x['f1']:.3f} | {x['cost']:.2f} | {x['depth']:.2f} |")
    L += ["", f"B7 sweep (diagonal of the 20 x 20 grid, B_0 = {info['B7_sweep']['mult']:g} c_ref):", "",
          "| tau_S | tau_M | F1 | cost |", "|---|---|---|---|"]
    for x in info["B7_sweep"]["rows"]:
        L.append(f"| {x['tau_S']:.3f} | {x['tau_M']:.3f} | {x['f1']:.3f} | {x['cost']:.2f} |")
    L += ["", "B9 / B10 per seed (validation AUC):", ""]
    for n in [n for n in main if summ[n]["id"] in ("B9", "B10")]:
        a = [curve(x)["auc"] for _, x in ep[ep.method == n].groupby("seed")]
        L.append(f"- {n}: " + ", ".join(f"{v:.4f}" for v in a))

    L += ["", "## RL agents (B12-B14)", ""]
    if traj is not None:
        L += ["B12 Search-R1, released v0.2 checkpoints (the paper's models), run with its own prompt, loop (at most 4 "
              "searches, then one final turn), greedy decoding, top-3 E5 passages from our index and server code; every "
              "turn one Kaggle round (`scripts/s13_agents.py`). Cost: each turn's input and output tokens priced as the "
              "same-size Qwen2.5 tier (3B as M, 7B as L), plus one retrieval per search.", "",
              "| Agent | Split | EM | F1 | Cost (c_ref) | Searches | Answered | Published EM |", "|---|---|---|---|---|---|---|---|"]
        g = traj.groupby(["agent", "split"])
        for (a, sp), d in g:
            pub = PUBLISHED.get((a, sp.replace("test_", ""))) if sp.startswith("test_") else None
            L.append(f"| {AGENT_NAME[a]} | {sp} | {d.em.mean():.3f} | {d.f1.mean():.3f} | {d.cost_cref.mean():.2f} | "
                     f"{d.searches.mean():.2f} | {d.answer.notna().mean():.3f} | {'' if pub is None else f'{pub:.3f}'} |")
        L += ["", "Reproduction check: NQ and HotpotQA rows against the paper (arXiv 2503.09516v5, Table 2 for PPO; "
              "GRPO values from its PPO-vs-GRPO table, taken from a secondary summary and not checked verbatim, so "
              "treat the GRPO comparison as indicative only). Ours are 500-question samples of each test set with "
              "float16 inference, so differences of a few points are expected (95% interval about ±0.04). Against "
              "the PPO rows: 7B is +0.02 on NQ and -0.04 on HotpotQA; 3B is -0.04 on NQ and -0.03 on HotpotQA, so "
              "our run sits at or slightly below the paper, at the edge of sampling noise.",
              "In the validation table, '(as run)' scores every answer whatever it cost (the agents are budget-blind); "
              "'(hard budget)' scores an episode 0 when it costs more than B_0, as the fixed strategies are in Stage 10.", ""]
    else:
        L += ["B12 Search-R1: not run yet (`scripts/s13_agents.py`).", ""]
    L += ["- B13 AutoSearch: dropped (plan step 5). The repository releases training code only, no checkpoint, and "
          "its recipe (verl PPO on multi-A100 nodes) cannot run on two T4s.",
          "- B14 Router-R1: dropped (plan step 5). The released router calls a pool of API-hosted LLMs "
          "(NVIDIA / Together keys, paid per token); running it as released needs those services, and re-pointing "
          "the pool at our tiers would be a reimplementation of its setting.", ""]

    best = max((n for n in main if summ[n]["family"] in ("baseline",) and summ[n]["id"] != "B11"), key=lambda n: summ[n]["auc"])
    b9 = max((n for n in main if summ[n]["id"] == "B9"), key=lambda n: summ[n]["auc"])
    L += ["## Outcome", "",
          f"On validation our method ({fmt_auc(ours)}) does not beat the strongest simple baselines once they share its "
          f"budget fallback: {best} reaches {summ[best]['auc']:.4f}, and several others are within 0.003 "
          f"(the seed spread of ours is ±{ours['auc_std']:.3f}). It is well above random actions at the same cost "
          f"(B11, {summ['B11 random at matched cost']['auc']:.4f}) and far below the oracle ({summ['Oracle']['auc']:.4f}). "
          f"Our training code with the tier fixed to L ({b9}: {fmt_auc(summ[b9])}) is higher than the full controller: "
          "with L almost always the best affordable answer, the extra tier choice is something behaviour cloning gets "
          f"wrong more often than right. Part of that gain is overspending, though: when L is not affordable the "
          f"restricted mask still forces it, so up to {max(summ[b9]['over']):.1%} of its episodes exceed B_0 "
          f"(ours {max(ours['over']):.1%}). These are validation numbers, where the knobs and checkpoints were chosen; "
          "Stage 14's test split gives the unbiased comparison.", ""]
    agents = [n for n in main if summ[n]["id"] == "B12"]
    if agents:
        run = max((n for n in agents if "(as run)" in n), key=lambda n: summ[n]["auc"])
        hard = max((n for n in agents if "(hard budget)" in n), key=lambda n: summ[n]["auc"])
        L += [f"The Search-R1 agents answer more accurately than any non-oracle method here when cost is ignored ({run}: F1 "
              f"{summ[run]['f1'][0]:.3f}) but are budget-blind and expensive: {summ[run]['cost'][0]:.2f} c_ref per "
              f"question on average, beyond most of the test budgets. Scored under the same hard budget as everything "
              f"else, the best of them ({hard}) reaches AUC {summ[hard]['auc']:.4f}, below ours. Their accuracy also "
              "comes from 3B / 7B models trained for search, which our Qwen2.5 tiers are not, so the as-run rows are "
              "a reference point rather than a like-for-like comparison.", ""]
    L += ["## Done-when", "",
          f"- [x] every baseline that could be run produces a result row on validation in our format "
          f"(`reports/stage13/results.csv`, {ep.method.nunique()} methods; per-question rows in `val_episodes.parquet`)",
          f"- [{'x' if traj is not None else ' '}] RL agents: Search-R1 run and checked against the paper; AutoSearch and "
          "Router-R1 documented as dropped", "",
          "Outputs: reports/stage13/ (results.csv, summary.json, val_episodes.parquet, routellm_mf.pt, fixed_node.json, "
          "B9/B10 checkpoints); data/stage13/ (training data, logs, agent trajectories; not in git)."]
    (ro / "summary.json").write_text(json.dumps({"methods": summ, "cache_baselines": {k: v for k, v in info.items()}},
                                                indent=1, default=float), encoding="utf-8")
    (rep / "STAGE_13_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
