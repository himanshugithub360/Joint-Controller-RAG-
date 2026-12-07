# ============================================================================================
# Stage 13: Baselines
# Source: scripts/s13_baselines.py (reference copy; the code that runs is the original)
# Role in this stage: Caches inputs, trains B9 / B10, runs every cache baseline on validation.
# ============================================================================================

"""Stage 13: baselines on the validation split, in the same output format as our method.

    python scripts/s13_baselines.py cache                      # B1-B8, B11, ours (Stage 12 final), oracle
    python scripts/s13_baselines.py ours --variant=tier_M --seed=0    # B9 (tier_S / tier_M / tier_L), B10 (depth)
    python scripts/s13_baselines.py report                     # reports/STAGE_13_REPORT.md, reports/stage13/

Every cache baseline is a policy run by the simulator's rollout (budgetrag.baselines), under the
same action mask, prices and scoring as the controller, except B7's cascade, whose extra calls
are added from the same arrays (budgetrag.baselines.cascade). Knobs (K, tier, threshold) are
chosen separately at each test budget on the training pool, then run once on validation.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.baselines import (ConfidenceStop, PlanPolicy, RestrictedMask, cascade_frame, curve,  # noqa: E402
                                 episodes, select_per_budget)
from budgetrag.baselines import routellm as rl  # noqa: E402
from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.controller import ControllerNet  # noqa: E402
from budgetrag.controller.bc import greedy_policy  # noqa: E402
from budgetrag.env import RandomPolicy, load_mask, oracle  # noqa: E402
from budgetrag.eval.curves import fixed_strategies  # noqa: E402
from s10_bc import arrays, c_ref, mults, set_data  # noqa: E402

DEPTH_OF_CLASS = {"A": 0, "B": 1, "C": 3}      # Adaptive-RAG: no retrieval / single-step / multi-step
N_SWEEP = 20
VARIANTS = ("tier_S", "tier_M", "tier_L", "depth")


def out_dir(cfg) -> Path:
    p = repo_path(cfg.paths.data) / "stage13"
    p.mkdir(parents=True, exist_ok=True)
    return p


def node_plan(a, n: int) -> tuple[int, int]:
    """(depth, K index) of a node on a single-K path ('' -> (0, 0))."""
    p = a.paths[n]
    if not p:
        return 0, 0
    ks = {int(x) for x in p.split("-")}
    if len(ks) != 1:
        raise ValueError(f"{p} mixes K values")
    return len(p.split("-")), a.k_choices.index(ks.pop())


def answer_logprob(cfg, a) -> np.ndarray:
    """(Q, N, T) mean token log-prob of each cached answer (Stage 6 store; -inf for an empty answer)."""
    cache = out_dir(cfg) / f"answer_logprob_{a.meta['split']}.npy"
    if cache.exists():
        return np.load(cache)
    work = repo_path(cfg.cache.work)
    nodes = pd.read_parquet(work / "nodes.parquet", columns=["qid", "path"] + [f"key_{t}" for t in a.tiers])
    nodes = nodes[nodes.qid.isin(set(a.qids))]
    con = sqlite3.connect(work / "gens.sqlite")
    lp = pd.read_sql("select key, mean_logprob from gens", con).set_index("key").mean_logprob
    con.close()
    qi = pd.Index(a.qids).get_indexer(nodes.qid)
    ni = pd.Index(a.paths).get_indexer(nodes.path)
    keep = ni >= 0
    out = np.full(a.shape, -np.inf)
    for t, tier in enumerate(a.tiers):
        v = lp.reindex(nodes[f"key_{tier}"]).to_numpy(dtype=float)
        out[qi[keep], ni[keep], t] = np.where(np.isfinite(v), v, -np.inf)[keep]
    np.save(cache, out)
    return out


def classifier_depth(cfg, a) -> np.ndarray:
    c = pd.read_parquet(repo_path(cfg.features.out) / "complexity.parquet").set_index("qid").pred
    return c.reindex(a.qids).map(DEPTH_OF_CLASS).to_numpy(dtype=np.int64)


def question_emb(cfg, a) -> np.ndarray:
    e = pd.read_parquet(repo_path(cfg.features.out) / "question_emb.parquet").set_index("qid").emb
    return np.stack(e.reindex(a.qids).to_numpy()).astype(np.float32)


def final_nets(cfg) -> list[tuple[int, ControllerNet]]:
    out = []
    for s in [int(x) for x in cfg.seeds.train]:
        ck = torch.load(repo_path(cfg.paths.reports) / "stage12" / f"final_seed{s}.pt", map_location="cpu",
                        weights_only=False)
        net = ControllerNet(obs_dim=int(ck["obs_dim"]))
        net.load_state_dict(ck["state_dict"])
        out.append((s, net.eval()))
    return out


def tag(df: pd.DataFrame, method: str, mid: str, family: str, seed: int = 0) -> pd.DataFrame:
    return df.assign(method=method, id=mid, family=family, seed=seed)


# ---- cache baselines ------------------------------------------------------------------------------

def cmd_cache(cfg) -> None:
    t0 = time.time()
    od = out_dir(cfg)
    save_run_config(cfg, od)
    tr, va = arrays(cfg, "train_pool"), arrays(cfg, str(cfg.bc.val_split))
    m, cr, ms = load_mask(cfg, str(cfg.env.view)), c_ref(cfg), mults(cfg)
    nK, T = len(va.k_choices), len(va.tiers)
    parts, info = [], {"choices": {}}

    def log(x):
        print(f"[{time.time() - t0:5.0f} s] {x}", flush=True)

    def plan(depth_fn, k, tier):
        return lambda a, mm: episodes(a, m, cr, PlanPolicy(depth_fn(a), k, tier, len(a.qids)), mm)

    # B1-B3: every fixed strategy, and each family with its strategy chosen per budget on the train pool
    fams = {}
    for bid, name, n, t in fixed_strategies(va):
        d, k = node_plan(va, n)
        run = plan(lambda a, d=d: d, k, t)
        fams.setdefault(bid, {})[name] = run
        parts.append(tag(run(va, ms), name, bid, "fixed strategy"))
    names_fixed = {}
    for bid, cfgs in fams.items():
        log(f"{bid}: {len(cfgs)} strategies")
        df, ch = select_per_budget(cfgs, tr, va, ms, log=log)
        parts.append(tag(df, f"{bid} (chosen per budget)", bid, "baseline"))
        info["choices"][bid] = ch
        names_fixed.update(cfgs)
    # the fixed node for B6, B7, B10: the B1-B3 strategy with the best training-pool AUC
    tr_auc = {name: curve(run(tr, ms))["auc"] for name, run in names_fixed.items()}
    best_name = max(tr_auc, key=tr_auc.get)
    bn = next(n for _, nm, n, _ in fixed_strategies(va) if nm == best_name)
    D, KI = node_plan(va, bn)
    info["fixed_node"] = {"strategy": best_name, "path": va.paths[bn], "depth": D, "k": va.k_choices[KI],
                          "train_auc": tr_auc[best_name]}
    (od / "fixed_node.json").write_text(json.dumps(info["fixed_node"], indent=2), encoding="utf-8")
    log(f"fixed node: {info['fixed_node']}")

    # B4: Adaptive-RAG class -> depth 0 / 1 / 3; K and tier chosen per budget
    cfgs = {f"K={va.k_choices[k]} {va.tiers[t]}": plan(lambda a: classifier_depth(cfg, a), k, t)
            for k in range(nK) for t in range(T)}
    log("B4: classifier depth")
    df, info["choices"]["B4"] = select_per_budget(cfgs, tr, va, ms, log=log)
    parts.append(tag(df, "B4 Adaptive-RAG classifier depth", "B4", "baseline"))
    dist = pd.Series(classifier_depth(cfg, va)).value_counts().sort_index()
    info["B4_val_depths"] = {int(k): int(v) for k, v in dist.items()}

    # B5: confidence stop; tau over 20 quantiles of the train pool's tentative log-probs (depth < 3)
    tl = tr.tent_logprob[:, tr.depth < tr.max_depth].ravel()
    taus = np.quantile(tl, np.linspace(0.025, 0.975, N_SWEEP))
    cfgs = {f"tau={tau:.3f} K={va.k_choices[k]} {va.tiers[t]}":
            (lambda a, mm, tau=tau, k=k, t=t: episodes(a, m, cr, ConfidenceStop(tau, k, t), mm))
            for tau in taus for k in range(nK) for t in range(T)}
    log(f"B5: {len(cfgs)} configs")
    df, info["choices"]["B5"] = select_per_budget(cfgs, tr, va, ms, log=log)
    parts.append(tag(df, "B5 confidence stop", "B5", "baseline"))
    best_kt = info["choices"]["B5"][float(max(ms))]["config"].split(" ", 1)[1]
    k5 = va.k_choices.index(int(best_kt.split()[0][2:]))
    t5 = va.tiers.index(best_kt.split()[1])
    info["B5_sweep"] = {"K": va.k_choices[k5], "tier": va.tiers[t5], "mult": float(max(ms)), "rows": [
        {"tau": float(tau), **{k: float(v[0]) for k, v in curve(episodes(va, m, cr, ConfidenceStop(tau, k5, t5),
                                                                          [max(ms)])).items() if k not in ("mults", "auc")}}
        for tau in taus]}

    # B6: RouteLLM mf router at the fixed node
    log("B6: RouteLLM mf")
    rec = rl.battles(tr.f1[:, bn, :], tr.tiers)
    ck = rl.train(question_emb(cfg, tr), rec, tr.tiers, repo_path(cfg.paths.third_party), od / "routellm", log=log)
    torch.save(ck, od / "routellm_mf.pt")
    s_tr, s_va = rl.scores(ck, question_emb(cfg, tr)), rl.scores(ck, question_emb(cfg, va))
    alphas = np.linspace(0.025, 0.975, N_SWEEP)
    sc = {id(tr): s_tr, id(va): s_va}
    cfgs = {f"alpha={al:.3f}": (lambda a, mm, al=al: episodes(a, m, cr, PlanPolicy(D, KI, rl.route(sc[id(a)], al),
                                                                                  len(a.qids)), mm))
            for al in alphas}
    df, info["choices"]["B6"] = select_per_budget(cfgs, tr, va, ms, log=log)
    parts.append(tag(df, "B6 RouteLLM mf tier router", "B6", "baseline"))
    info["routellm"] = {k: v for k, v in ck.items() if k != "state_dict"}
    info["routellm"]["val_tier_share_by_alpha"] = {f"{al:.3f}": np.bincount(rl.route(s_va, al), minlength=T).tolist()
                                                   for al in alphas}

    # B7: FrugalGPT cascade S -> M -> L at the fixed node; thresholds from 20 quantiles each
    log("B7: cascade")
    lp_tr, lp_va = answer_logprob(cfg, tr), answer_logprob(cfg, va)
    lps = {id(tr): lp_tr, id(va): lp_va}
    grid = [np.quantile(lp_tr[:, bn, t][np.isfinite(lp_tr[:, bn, t])], np.linspace(0.025, 0.975, N_SWEEP))
            for t in range(T - 1)]
    cfgs = {}
    for t1 in grid[0]:
        for t2 in grid[1]:
            cfgs[f"tau_S={t1:.3f} tau_M={t2:.3f}"] = (lambda a, mm, taus=(t1, t2): cascade_frame(
                a, m, cr, lps[id(a)], D, KI, taus, mm))
    df, info["choices"]["B7"] = select_per_budget(cfgs, tr, va, ms, log=log)
    parts.append(tag(df.drop(columns="calls"), "B7 FrugalGPT cascade", "B7", "baseline"))
    info["B7_sweep"] = {"mult": float(max(ms)), "rows": [
        {"tau_S": float(t1), "tau_M": float(t2), **{k: float(v[0]) for k, v in curve(cascade_frame(
            va, m, cr, lp_va, D, KI, (t1, t2), [max(ms)])).items() if k not in ("mults", "auc")}} for t1, t2 in zip(*grid)]}

    # B8: B4's depth and B6's tier, chosen separately (no joint decision)
    cfgs = {f"alpha={al:.3f} K={va.k_choices[k]}":
            (lambda a, mm, al=al, k=k: episodes(a, m, cr, PlanPolicy(classifier_depth(cfg, a), k,
                                                                     rl.route(sc[id(a)], al), len(a.qids)), mm))
            for al in alphas for k in range(nK)}
    log("B8: classifier depth + router tier")
    df, info["choices"]["B8"] = select_per_budget(cfgs, tr, va, ms, log=log)
    parts.append(tag(df, "B8 classifier depth + RouteLLM tier", "B8", "baseline"))

    # ours (Stage 12 final checkpoints) and B11: random actions at the same mean cost per budget
    log("ours and B11")
    ours = {s: episodes(va, m, cr, greedy_policy(net), ms) for s, net in final_nets(cfg)}
    for s, df in ours.items():
        parts.append(tag(df, "Ours (Stage 12 final)", "ours", "ours", s))
    target = pd.concat(ours.values()).groupby("mult").cost.mean()
    seeds = [int(x) for x in cfg.seeds.train]
    info["B11"] = {}
    for mlt in ms:
        def cost_at(p):
            return float(np.mean([episodes(va, m, cr, RandomPolicy(nK, p), [mlt], seed=s).cost.mean() for s in seeds]))
        lo, hi = 0.0, 1.0                      # cost falls as P(answer) rises
        for _ in range(25):
            mid = (lo + hi) / 2
            if cost_at(mid) > target[mlt]:
                lo = mid
            else:
                hi = mid
        p = (lo + hi) / 2
        for s in seeds:
            parts.append(tag(episodes(va, m, cr, RandomPolicy(nK, p), [mlt], seed=s), "B11 random at matched cost",
                             "B11", "baseline", s))
        info["B11"][float(mlt)] = {"p_answer": p, "target_cost": float(target[mlt]), "cost": cost_at(p)}
        log(f"B11 @ {mlt:g}: P(answer) {p:.3f}, cost {info['B11'][float(mlt)]['cost']:.3f} vs ours {target[mlt]:.3f}")

    # oracle (upper bound), same rows
    Q = len(va.qids)
    for mlt in ms:
        o = oracle(va, mlt * cr)
        parts.append(tag(pd.DataFrame({"qid": va.qids, "mult": float(mlt), "f1": o["f1"], "em": o["em"].astype(float),
                                       "cost": o["cost"] / cr, "over": o["over"], "depth": va.depth[o["node"]],
                                       "tier": np.asarray(va.tiers)[o["tier"]]}), "Oracle", "oracle", "oracle"))
    ep = pd.concat(parts, ignore_index=True)
    ep["split"] = va.meta["split"]
    ep.to_parquet(od / "val_episodes.parquet", index=False)
    info["seconds"] = round(time.time() - t0, 1)
    (od / "cache_baselines.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    log(f"wrote {len(ep):,} episode rows ({ep.method.nunique()} methods) to {od / 'val_episodes.parquet'}")


# ---- B9 / B10: our training code with the action set restricted ------------------------------------

def restricted(cfg, variant: str, base) -> RestrictedMask:
    if variant.startswith("tier_"):
        return RestrictedMask(base, tier=list(cfg.models.tiers).index(variant[5:]))
    fx = json.loads((out_dir(cfg) / "fixed_node.json").read_text(encoding="utf-8"))
    return RestrictedMask(base, depth=int(fx["depth"]), k=list(cfg.retrieval.K_choices).index(int(fx["k"])))


def cmd_ours(cfg, variant: str, seed: int) -> None:
    from budgetrag.controller.bc import evaluate, train
    if variant not in VARIANTS:
        raise SystemExit(f"variant must be one of {VARIANTS}")
    torch.set_num_threads(int(cfg.bc.threads))
    od = out_dir(cfg) / "ours"
    od.mkdir(exist_ok=True)
    t0 = time.time()
    rm = restricted(cfg, variant, load_mask(cfg, str(cfg.env.view)))
    cr, ms = c_ref(cfg), mults(cfg)
    dpath = od / f"{variant}_train.npz"
    if dpath.exists():
        from s10_bc import load_data
        d = load_data(dpath)
    else:                       # the Stage 10 recipe (set labels on the Stage 7 budget draws), restricted mask
        tr = arrays(cfg, "train_pool")
        lab = pd.read_parquet(repo_path(cfg.env.outputs) / "oracle_train_pool.parquet")
        qi = pd.Index(tr.qids).get_indexer(lab.qid)
        draws = []
        for dr in sorted(lab.draw.unique()):
            x = lab[lab.draw == dr]
            b = np.full(len(tr.qids), np.nan)
            b[qi[x.index]] = x.budget.to_numpy()
            draws.append(b)
        d = set_data(tr, rm, cr, draws)
        from s10_bc import save_data
        save_data(dpath, d)
    va = arrays(cfg, str(cfg.bc.val_split))

    def validate(net):
        ev = evaluate(net, va, rm, cr, ms)
        return {"auc": ev["auc"], "val_f1": [x["f1"] for x in ev["budgets"]], "val_over": ev["over"]}

    print(f"{variant} ({rm.describe()}) seed {seed}: {len(d):,} labelled states", flush=True)
    net, hist, best = train(d, seed, lr=float(cfg.bc.lr), batch=int(cfg.bc.batch), epochs=int(cfg.bc.epochs),
                            clip=float(cfg.bc.grad_clip), weight_decay=float(cfg.bc.weight_decay),
                            dropout=float(cfg.bc.dropout), set_loss=str(cfg.bc.set_loss),
                            patience=cfg.bc.get("patience"), validate=validate)
    ev = evaluate(net, va, rm, cr, ms)
    torch.save({"state_dict": net.state_dict(), "obs_dim": int(d.obs.shape[1]), "seed": seed, "variant": variant,
                "restriction": rm.describe(), "best_epoch": best, "val_auc": ev["auc"]}, od / f"{variant}_seed{seed}.pt")
    (od / f"{variant}_history_seed{seed}.json").write_text(json.dumps(
        {"variant": variant, "seed": seed, "best_epoch": best, "history": hist, "final": ev, "states": len(d),
         "seconds": round(time.time() - t0, 1)}, indent=1, default=float), encoding="utf-8")
    print(f"{variant} seed {seed}: best epoch {best}, val AUC {ev['auc']:.4f} ({time.time() - t0:.0f} s)", flush=True)


def ours_frames(cfg) -> list[pd.DataFrame]:
    """B9 / B10 checkpoints run on validation with their restricted masks (episode rows)."""
    od = out_dir(cfg) / "ours"
    va = arrays(cfg, str(cfg.bc.val_split))
    base, cr, ms = load_mask(cfg, str(cfg.env.view)), c_ref(cfg), mults(cfg)
    out = []
    for v in VARIANTS:
        rm = restricted(cfg, v, base)
        bid = "B10" if v == "depth" else "B9"
        for s in [int(x) for x in cfg.seeds.train]:
            f = od / f"{v}_seed{s}.pt"
            if not f.exists():
                raise SystemExit(f"missing {f}: run `s13_baselines.py ours --variant={v} --seed={s}`")
            ck = torch.load(f, map_location="cpu", weights_only=False)
            net = ControllerNet(obs_dim=int(ck["obs_dim"]))
            net.load_state_dict(ck["state_dict"])
            out.append(tag(episodes(va, rm, cr, greedy_policy(net.eval()), ms),
                           f"{bid} ours, {rm.describe()}", bid, "ours (restricted)", s))
    return out


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("cache", "ours", "report"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    opts = {k[2:]: v for k, v in (x.split("=", 1) for x in rest if x.startswith("--"))}
    cfg = load_config([x for x in rest if not x.startswith("--")])
    if cmd == "cache":
        return cmd_cache(cfg)
    if cmd == "ours":
        return cmd_ours(cfg, opts.get("variant", "tier_M"), int(opts.get("seed", 0)))
    from s13_report import report
    return report(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
