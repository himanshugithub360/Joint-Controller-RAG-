# ====================================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: scripts/s07_sim.py (reference copy; the code that runs is the original)
# Role in this stage: Simulator speed, oracle labels for the training pool, oracle and random curves, report.
# ====================================================================================================

"""Stage 7: simulator speed, oracle labels and curves, the stage report.

    python scripts/s07_sim.py partial    # development only: the validation cache down to the deepest
                                         # level whose calls are all in the gen store -> data/stage7/
    python scripts/s07_sim.py bench      # simulator steps per second on one core
    python scripts/s07_sim.py oracle     # oracle labels (train pool x 20 budgets) and curves per split
    python scripts/s07_sim.py report     # reports/STAGE_7_REPORT.md (also reads the gate's results)

Every command uses data/cache/<split>/ when it exists; before Stage 6 is built, `partial` gives the
validation split a stand-in so the code can be exercised (reported as such).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # "one core" for the speed test
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.env import (RandomPolicy, VecBudgetRAGEnv, action_names, gate_policies, load_mask,  # noqa: E402
                           load_split, oracle, rollout)
from budgetrag.env.mask import MaskTable, mask_rows  # noqa: E402


# ---- inputs -------------------------------------------------------------------------------

def out_dir(cfg) -> Path:
    d = repo_path(cfg.env.outputs)
    d.mkdir(parents=True, exist_ok=True)
    return d


def partial_path(cfg) -> Path:
    return out_dir(cfg) / "partial_val.parquet"


def c_ref(cfg, view: str) -> float:
    b5 = json.loads((repo_path(cfg.paths.reports) / "stage5" / "budgets.json").read_text(encoding="utf-8"))
    return float(b5[view]["c_ref"])


def splits_available(cfg) -> list[str]:
    root = repo_path(cfg.cache.out)
    have = [s for s in cfg.cache.splits if any((root / s).glob("shard_*.parquet"))]
    if not have and partial_path(cfg).exists():
        return ["val"]
    return have


def is_partial(cfg) -> bool:
    return not any((repo_path(cfg.cache.out) / "val").glob("shard_*.parquet"))


def arrays_for(cfg, split: str, keep_answers: bool = False):
    view = str(cfg.env.view)
    frame = None
    if is_partial(cfg):
        if split != "val" or not partial_path(cfg).exists():
            raise SystemExit(f"no cache for {split}: build Stage 6 (or run `partial` for the validation stand-in)")
        frame = pd.read_parquet(partial_path(cfg))
    return load_split(cfg, split, view, keep_answers=keep_answers, frame=frame)


def mask_for(cfg, a) -> MaskTable:
    """Stage 6's training-pool table; on the partial stand-in, the stand-in's own percentiles."""
    view = str(cfg.env.view)
    if is_partial(cfg):
        df = pd.read_parquet(partial_path(cfg))
        rows = mask_rows(df, float(cfg.cost.mask_quantile), (view,))
        return MaskTable.from_rows(rows, view, cfg.retrieval.K_choices, list(cfg.models.tiers), a.max_depth,
                                   source="partial validation cache (development stand-in)")
    return load_mask(cfg, view)


# ---- commands -----------------------------------------------------------------------------

def cmd_partial(cfg) -> None:
    import s06_cache as s6
    from s06_build import assemble
    gs = s6.gens(cfg)
    nodes = pd.read_parquet(s6.nodes_path(cfg))
    q = s6.questions(cfg).set_index("qid")
    tr = s6.tiers(cfg)
    val = nodes[nodes.split == "val"]
    for d in range(int(val.depth.max()), -1, -1):
        n = val[val.depth <= d]
        keys = list(n.key_tentative) + [k for k in n.key_subquery if isinstance(k, str)] + \
            [k for t in tr["answer"] for k in n[f"key_{t}"]]
        if len(gs.has(keys)) == len(set(keys)):
            break
    else:
        raise SystemExit("no complete level in the gen store")
    # sub-queries written at the deepest level are not needed (no child is in the stand-in)
    n = n.assign(key_subquery=[k if dep < d else None for k, dep in zip(n.key_subquery, n.depth)])
    df = assemble(cfg, gs, tr, n, q)
    df.to_parquet(partial_path(cfg), index=False)
    print(f"partial validation cache to depth {d}: {len(df):,} rows, {df.qid.nunique()} questions -> {partial_path(cfg)}")


def cmd_bench(cfg) -> dict:
    a = arrays_for(cfg, "train_pool" if "train_pool" in splits_available(cfg) else "val")
    m = mask_for(cfg, a)
    cr = c_ref(cfg, str(cfg.env.view))
    n, total = int(cfg.env.bench_envs), int(cfg.env.bench_steps)
    env = VecBudgetRAGEnv(a, m, cr, num_envs=n, train_range=tuple(cfg.cost.train_budget), seed=0)
    pol = RandomPolicy(len(a.k_choices))
    rng = np.random.default_rng(0)
    obs, info = env.reset(seed=0)
    steps = episodes = over = 0
    t0 = time.perf_counter()
    while steps < total:
        obs, r, term, _, info = env.step(pol(obs, info["mask"], rng))
        steps += n
        episodes += int(term.sum())
        over += int(info["final"]["over"].sum())
    dt = time.perf_counter() - t0
    res = {"split": a.meta["split"], "envs": n, "steps": steps, "seconds": dt, "steps_per_s": steps / dt,
           "episodes": episodes, "mean_steps_per_episode": steps / max(episodes, 1),
           "over_budget_share": over / max(episodes, 1), "max_depth": a.max_depth,
           "threads": os.environ.get("OMP_NUM_THREADS")}
    (out_dir(cfg) / "bench.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{steps:,} steps in {dt:.2f} s = {steps / dt:,.0f} steps/s on {a.meta['split']} "
          f"(depth {a.max_depth}, {n} envs, one thread)")
    return res


def _curve(cfg, a, m, cr) -> list[dict]:
    rows = []
    Q, N, T = a.shape
    total = a.reach[:, :, None] + a.ans_cost
    names = action_names(a.k_choices, a.tiers)
    for mult in cfg.cost.test_budgets:
        b = float(mult) * cr
        free = oracle(a, b)
        masked = oracle(a, b, m, respect_mask=True)
        fixed = (a.f1 * (total <= b)).mean(0)                             # (N, T): F1, 0 when over budget
        bn, bt = np.unravel_index(np.argmax(fixed), fixed.shape)
        row = {"split": a.meta["split"], "mult": float(mult), "oracle_f1": float(free["f1"].mean()),
               "oracle_cost": float(free["cost"].mean() / cr), "oracle_over": float(free["over"].mean()),
               "masked_oracle_f1": float(masked["f1"].mean()), "masked_oracle_cost": float(masked["cost"].mean() / cr),
               "masked_oracle_over": float((masked["cost"] > b * (1 + 1e-9)).mean()),
               "best_fixed": f"{a.paths[bn] or 'root'} {a.tiers[bt]}", "best_fixed_f1": float(fixed[bn, bt]),
               "oracle_ge_fixed": bool((free["f1"][:, None, None] >= a.f1 * (total <= b) - 1e-9).all())}
        for pol in gate_policies(len(a.k_choices)):
            r = rollout(a, m, cr, pol, np.arange(Q), b, seed=0)
            row[f"{pol.name}_f1"] = float(r["f1"].mean())
            row[f"{pol.name}_cost"] = float(r["cost"].mean() / cr)
            row[f"{pol.name}_over"] = float(r["over"].mean())
            row[f"{pol.name}_max_steps"] = int(r["steps"].max())
        act = pd.Series([names[x[-1]] for x in masked["actions"]]).value_counts(normalize=True)
        row["masked_oracle_tiers"] = {k: round(float(v), 4) for k, v in act.items()}
        row["masked_oracle_depth"] = float(np.mean([len(x) - 1 for x in masked["actions"]]))
        rows.append(row)
    return rows


def cmd_oracle(cfg) -> None:
    view = str(cfg.env.view)
    cr = c_ref(cfg, view)
    curves = []
    for split in splits_available(cfg):
        a = arrays_for(cfg, split)
        m = mask_for(cfg, a)
        curves += _curve(cfg, a, m, cr)
        print(f"{split}: oracle curves at {len(cfg.cost.test_budgets)} budgets ({len(a.qids)} questions)")
        if split == "train_pool" or (is_partial(cfg) and split == "val"):
            rng = np.random.default_rng(int(cfg.env.oracle_seed))
            lo, hi = cfg.cost.train_budget
            parts = []
            for draw in range(int(cfg.env.oracle_budgets_per_q)):
                mult = rng.uniform(float(lo), float(hi), len(a.qids))
                lab = oracle(a, mult * cr, m, respect_mask=True)
                free = oracle(a, mult * cr)
                parts.append(pd.DataFrame({"qid": a.qids, "draw": draw, "mult": mult, "budget": mult * cr,
                                           "actions": lab["actions"], "path": [a.paths[n] for n in lab["node"]],
                                           "tier": [a.tiers[t] for t in lab["tier"]], "f1": lab["f1"],
                                           "cost": lab["cost"], "over": lab["over"], "free_f1": free["f1"],
                                           "free_cost": free["cost"]}))
            lab = pd.concat(parts, ignore_index=True)
            f = out_dir(cfg) / f"oracle_{split}.parquet"
            lab.to_parquet(f, index=False)
            print(f"    {len(lab):,} oracle labels -> {f} (mean F1 {lab.f1.mean():.3f}, "
                  f"unmasked {lab.free_f1.mean():.3f}, over budget {lab.over.mean():.2%})")
    (out_dir(cfg) / "oracle_curves.json").write_text(json.dumps({"view": view, "c_ref": cr, "partial": is_partial(cfg),
                                                                 "curves": curves}, indent=2), encoding="utf-8")


def cmd_report(cfg) -> None:
    od = out_dir(cfg)
    rep = repo_path(cfg.paths.reports)
    bench = json.loads((od / "bench.json").read_text()) if (od / "bench.json").exists() else None
    oc = json.loads((od / "oracle_curves.json").read_text()) if (od / "oracle_curves.json").exists() else None
    gate_f = repo_path(cfg.env.gate.work) / "compare.json"
    gate = json.loads(gate_f.read_text()) if gate_f.exists() else None
    partial = is_partial(cfg)
    a = arrays_for(cfg, "val")
    m = mask_for(cfg, a)
    cr = c_ref(cfg, str(cfg.env.view))
    L = ["# Stage 7 report: simulator, oracle and the faithfulness gate", ""]
    if partial:
        L += [f"**Development run on a stand-in.** The Stage 6 cache is not built yet, so this uses the validation "
              f"trees down to depth {a.max_depth} (every call finished so far). Numbers will change on the full cache.", ""]
    L += ["## Setup", "",
          f"- Price view `{cfg.env.view}`, c_ref = {cr * 1e6:.2f} micro-USD; actions {action_names(a.k_choices, a.tiers)}.",
          f"- Mask estimates: {m.source}, the {int(100 * cfg.cost.mask_quantile)}th percentile per action and depth "
          "(in c_ref):", "", "| Action | " + " | ".join(f"Depth {d}" for d in range(m.max_depth + 1)) + " |",
          "|---|" + "---|" * (m.max_depth + 1)]
    for j, k in enumerate(m.k_choices):
        L.append(f"| RETRIEVE({k}) | " + " | ".join(f"{m.ret[d, j] / cr:.2f}" for d in range(m.max_depth)) + " | - |")
    for j, t in enumerate(m.tiers):
        L.append(f"| ANSWER({t}) | " + " | ".join(f"{m.ans[d, j] / cr:.2f}" for d in range(m.max_depth + 1)) + " |")
    L += ["", "## Simulator speed", ""]
    if bench:
        L += [f"{bench['steps']:,} steps of a uniform random policy over {bench['envs']:,} parallel episodes in "
              f"{bench['seconds']:.2f} s on one thread: **{bench['steps_per_s']:,.0f} steps/s** "
              f"({bench['split']}, depth {bench['max_depth']}, {bench['mean_steps_per_episode']:.2f} steps per episode).", ""]
    else:
        L += ["Not run (`python scripts/s07_sim.py bench`).", ""]
    checks = {}
    if oc:
        L += ["## Oracle and random policies by budget", "",
              "F1 and mean cost (in c_ref) per test budget. *Oracle*: best within-budget path (the upper bound). "
              "*Masked oracle*: also allowed by the action mask at every step (the behaviour-cloning labels). "
              "*Best fixed*: the single path and tier with the best mean F1 when over-budget answers score 0. "
              "Random policies act uniformly among allowed actions (answer-leaning: ANSWER with p = 0.7; "
              "retrieve-leaning: p = 0.2). *Over* is the share of episodes whose real cost exceeds B_0.", ""]
        L += ["| Split | B_0 | Oracle F1 | Cost | Masked oracle F1 | Cost | Best fixed | F1 | Uniform F1 | Cost | Over |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in oc["curves"]:
            L.append(f"| {r['split']} | {r['mult']:g} | {r['oracle_f1']:.3f} | {r['oracle_cost']:.2f} | "
                     f"{r['masked_oracle_f1']:.3f} | {r['masked_oracle_cost']:.2f} | {r['best_fixed']} | "
                     f"{r['best_fixed_f1']:.3f} | {r['uniform_f1']:.3f} | {r['uniform_cost']:.2f} | {r['uniform_over']:.2%} |")
        over = {p: max(r[f"{p}_over"] for r in oc["curves"]) for p in ("uniform", "answer-leaning", "retrieve-leaning")}
        L += ["", "Largest over-budget share of each random policy across budgets and splits: " +
              ", ".join(f"{p} {v:.2%}" for p, v in over.items()) + ". The mask uses percentile estimates, so a call "
              "dearer than its percentile can overspend; the fallback ANSWER(S) at the smallest budgets does too.", ""]
        checks["episodes end within max_depth + 1 steps"] = all(
            r[f"{p}_max_steps"] <= a.max_depth + 1 for r in oc["curves"] for p in over)
        checks["oracle F1 >= every fixed path's F1 at the same budget"] = all(r["oracle_ge_fixed"] for r in oc["curves"])
    L += ["## Faithfulness gate", ""]
    if gate:
        g = gate
        L += [f"{g['episodes']} episodes ({g['questions']} validation questions x 3 random policies) run live "
              "(fresh E5 search, every LLM call re-run on Kaggle) and in the simulator.", "",
              f"- Identical answers: **{g['answer_match']:.2%}** (rule: at least {cfg.env.gate.answer_match:.0%}).",
              f"- Mean cost: live {g['live_cost'] / cr:.3f} vs simulated {g['sim_cost'] / cr:.3f} c_ref, "
              f"difference **{g['cost_rel_diff']:.3%}** (rule: under {cfg.env.gate.cost_tol:.0%}).",
              f"- Identical F1: {g['f1_match']:.2%}; identical evidence per node: {g['evidence_match']:.2%}; "
              f"identical helper outputs: {g['helper_match']:.2%}; identical tier answers (raw text): {g['raw_match']:.2%}.",
              f"- Live episodes whose actions the live mask would not have allowed: {g['live_mask_violations']}.", "",
              f"Gate: **{'PASS' if g['pass'] else 'FAIL'}**.", ""]
        if not g["pass"]:
            L += ["Mismatches by cause (first difference along the path):", ""] + \
                 [f"- {k}: {v}" for k, v in g.get("causes", {}).items()] + [""]
    else:
        L += ["Not run yet (`scripts/s07_gate.py`).", ""]
    L += ["## Checks", ""] + [f"- {k}: **{'yes' if v else 'no'}**" for k, v in checks.items()]
    fast = bool(bench and bench["steps_per_s"] >= 10_000)
    L += ["", "## Done when", "", f"- The gate passes: **{'yes' if gate and gate['pass'] else 'not yet'}**.",
          f"- The simulator runs at least 10,000 steps per second on one core: **{'yes' if fast else 'no'}**.", ""]
    rep.joinpath("stage7").mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, rep / "stage7")
    (rep / "STAGE_7_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {rep / 'STAGE_7_REPORT.md'}")


def main(argv: list[str]) -> None:
    cmds = {"partial": cmd_partial, "bench": cmd_bench, "oracle": cmd_oracle, "report": cmd_report}
    if not argv or argv[0] not in cmds:
        raise SystemExit(__doc__)
    cfg = load_config(argv[1:])
    cmds[argv[0]](cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
