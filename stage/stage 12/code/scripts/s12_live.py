# ====================================================================================================
# Stage 12: Live fine-tuning
# Source: scripts/s12_live.py (reference copy; the code that runs is the original)
# Role in this stage: Builds the live_ft questions' trees with fresh calls, then fine-tunes each seed with PPOLag on them.
# ====================================================================================================

"""Stage 12: live fine-tuning on the 500 live_ft questions (lite profile).

Live episodes need real E5 searches (here) and real LLM calls (Kaggle GPUs). Greedy decoding makes
every call deterministic, and a question's decision tree has 15 nodes x 3 answer tiers, so instead of
calling the models inside the PPO loop the stage runs every live_ft question's full tree once,
fresh (nothing taken from the Stage 6 or 7 stores), exactly as Stage 6 built the cache:

    python scripts/s12_live.py round 1       # depth 0-1 jobs -> kaggle/stage6/r12c1/
    bash scripts/publish_jobs.sh r12c1       # job files -> branch stage6-jobs
    #   Kaggle: bash kaggle/run_stage6.sh 12c1 "00"; unzip into data/stage12/work/r1/<zip name>/
    python scripts/s12_live.py round 2       # ingests round 1, searches the sub-queries, depth 2
    python scripts/s12_live.py round 3       # the same for depth 3
    python scripts/s12_live.py build         # ingests round 3, writes the live_ft cache + node features

Every live episode on these questions is then an exact lookup, and the PPOLag fine-tuning
(Stage 11's adapter, from each BC seed) runs on CPU:

    python scripts/s12_live.py finetune --seed=0      # ... seeds 0-4
    python scripts/s12_live.py report                # before/after table, final_seed{0..4}.pt

The final checkpoint of each seed is the BC start or a fine-tuned epoch, whichever has the best
validation AUC (Stage 11 found no PPO checkpoint worth carrying, so BC is the starting point).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402

LIVE_KEYS = ("split", "work", "cache_out", "round_prefix")


def live_cfg(rest: list[str]):
    """The config with cache.* pointed at the live_ft tree (its own work dir, store, job dirs, cache)."""
    base = load_config(rest)
    L = base.live
    over = [f"cache.splits=[{L.split}]", f"cache.work={L.work}", f"cache.out={L.cache_out}",
            f"cache.round_prefix={L.round_prefix}"]
    return load_config(over + rest)


# ---- build ----------------------------------------------------------------------------------

def cmd_build(cfg) -> None:
    import s06_build as b6
    import s06_cache as s6
    import s08_features as s8
    from budgetrag.cache import tree
    from budgetrag.features import NAMES, node_features

    t0 = time.time()
    gs = s6.gens(cfg)
    for r in (1, 2, 3):
        if (s6.jobs_dir(cfg, r) / "meta.json").exists():
            s6.ingest(cfg, r, gs)
    tr = s6.tiers(cfg)
    q = s6.questions(cfg).set_index("qid")
    nodes = pd.read_parquet(s6.nodes_path(cfg))
    n_nodes = len(tree.paths(cfg.retrieval.K_choices, int(cfg.cache.max_depth)))
    per_q = nodes.groupby("qid").size()
    if (per_q != n_nodes).any() or len(per_q) != len(q):
        raise SystemExit(f"tree incomplete: {int((per_q != n_nodes).sum())} questions without {n_nodes} nodes, "
                         f"{len(q) - len(per_q)} without nodes: run the remaining rounds")
    cache = b6.assemble(cfg, gs, tr, nodes, q)
    files = b6.write_cache(cfg, cache)
    print(f"wrote {len(cache):,} rows in {len(files)} file(s) under {repo_path(cfg.cache.out)}")

    # node features, standardised later with the Stage 8 train-pool scaler (not refitted)
    qr = s8.question_records(cfg)
    ch = s8.cache_chains(cfg)
    pn, sc = s8.PassageNorm(cfg), s8.scales(cfg)
    keys = list(ch)
    X = np.stack([node_features(qr[a], ch[(a, p)], pn, sc) for a, p in keys])
    # A helper call that hit the context limit with no output token has no mean log-prob; give it
    # the training pool's lowest value (least confident), the reading an empty answer deserves.
    j = NAMES.index("tent_logprob")
    empty = ~np.isfinite(X[:, j])
    if empty.any():
        stats = pd.read_csv(repo_path(cfg.features.out) / "feature_stats.csv").set_index("name")
        X[empty, j] = float(stats.at["tent_logprob", "min"])
        print(f"{int(empty.sum())} node(s) with an empty tentative answer: tent_logprob set to the train-pool minimum "
              f"{stats.at['tent_logprob', 'min']:.3f}: {[keys[i] for i in np.flatnonzero(empty)]}")
    if not np.isfinite(X).all():
        bad = np.where(~np.isfinite(X).all(0))[0]
        raise SystemExit(f"non-finite features: {[NAMES[j] for j in bad]}")
    look = {k: X[i] for i, k in enumerate(keys)}
    for f in files:
        df = pd.read_parquet(f)
        df["features"] = [look[(a, p)] for a, p in zip(df.qid, df.path)]
        df.to_parquet(f, index=False)
    out = repo_path(cfg.live.out)
    save_run_config(cfg, out)
    summary = cache_summary(cfg, cache, X)
    summary["empty_tentative_nodes"] = [list(keys[i]) for i in np.flatnonzero(empty)]
    (out / "live_cache.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"{len(keys)} nodes x {X.shape[1]} features ({time.time() - t0:.0f} s)")


def cache_summary(cfg, cache: pd.DataFrame, X: np.ndarray) -> dict:
    """live_ft next to the cached validation split: F1 by tier and depth, best node, Kaggle GPU time."""
    val = pd.concat([pd.read_parquet(f) for f in sorted((repo_path(cfg.paths.data) / "cache" / "val").glob("shard_*.parquet"))],
                    ignore_index=True)

    def stats(d):
        return {"questions": int(d.qid.nunique()), "rows": int(len(d)),
                "f1_by_tier_depth": {t: [round(float(x), 4) for x in d[d.tier == t].groupby("depth").f1.mean()]
                                     for t in sorted(d.tier.unique())},
                "best_node_f1": {t: round(float(d[d.tier == t].groupby("qid").f1.max().mean()), 4)
                                 for t in sorted(d.tier.unique())},
                "best_any_f1": round(float(d.groupby("qid").f1.max().mean()), 4),
                "datasets": d.drop_duplicates("qid").dataset.value_counts().to_dict()}
    return {"live_ft": {**stats(cache), "gpu_hours": round(float(cache.gpu_s.sum()) / 3600, 2)},
            "val": stats(val), "feature_dims": int(X.shape[1])}


# ---- fine-tuning ----------------------------------------------------------------------------------

def cmd_finetune(cfg, seed: int, tag: str) -> None:
    from budgetrag.controller.bc import evaluate
    from budgetrag.controller.ppo_lag import run
    from budgetrag.env import action_names, load_mask
    from s10_bc import arrays, c_ref, mults
    from s11_ppo import bc_ckpt

    p, L = cfg.ppo, cfg.live
    torch.set_num_threads(int(p.threads))
    base = load_config([])                           # validation reads the Stage 6 cache
    a = arrays(cfg, str(L.split))
    va = arrays(base, str(p.val_split))
    m = load_mask(cfg, str(cfg.env.view))
    cr, ms = c_ref(cfg), mults(cfg)
    od = repo_path(L.out) / tag
    od.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, od)
    ck = bc_ckpt(cfg, seed)
    lr = float(p.actor_lr) * float(L.actor_lr_factor)
    n_ep = int(L.budgets_per_q) * len(a.qids)          # one pass: every question x 3 budgets
    steps = int(L.steps_per_epoch)
    epochs = int(L.epochs)
    logf = open(od / f"log_seed{seed}.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    def validate(net):
        ev = evaluate(net, va, m, cr, ms)
        return {"auc": ev["auc"], "val_f1": [x["f1"] for x in ev["budgets"]],
                "val_cost": [x["cost"] for x in ev["budgets"]], "val_over": ev["over"]}

    def save(net, best_epoch, ev):
        torch.save({"state_dict": net.state_dict(), "obs_dim": int(ck["obs_dim"]), "seed": seed,
                    "best_epoch": best_epoch, "val_auc": ev["auc"], "bc_val_auc": float(ck["val_auc"]),
                    "actor_lr": lr, "source": "stage12 PPOLag fine-tuning on live_ft",
                    "feature_names": ck.get("feature_names"), "actions": action_names(va.k_choices, va.tiers)},
                   od / f"ft_seed{seed}.pt")

    def dump(hist, final=None, best_epoch=None, seconds=None):
        (od / f"history_seed{seed}.json").write_text(json.dumps(
            {"seed": seed, "tag": tag, "actor_lr": lr, "steps_per_epoch": steps, "epochs": epochs,
             "episodes_per_pass": n_ep, "bc_val_auc": float(ck["val_auc"]), "best_epoch": best_epoch,
             "seconds": seconds, "complete": final is not None, "final": final, "history": hist},
            indent=1, default=float), encoding="utf-8")

    log(f"seed {seed} tag {tag}: PPOLag from BC on {len(a.qids)} live_ft questions, beta {p.beta}, actor lr {lr:g}, "
        f"{epochs} epochs x {steps} steps ({p.num_envs} envs; one pass = {n_ep} episodes), BC val AUC {ck['val_auc']:.4f}")
    net, hist, info = run(
        a, m, cr, ck["state_dict"], seed, algo=str(p.algo), beta=float(p.beta), actor_lr=lr,
        critic_lr=float(p.critic_lr), num_envs=int(p.num_envs), steps_per_epoch=steps, epochs=epochs,
        update_iters=int(p.update_iters), batch=int(p.batch), clip=float(p.clip), gamma=float(p.gamma),
        lam=float(p.gae_lambda), entropy=tuple(float(x) for x in L.entropy), critic_warmup=int(L.critic_warmup),
        max_grad_norm=float(p.max_grad_norm), eval_every=1, validate=validate,
        train_range=tuple(float(x) for x in cfg.cost.train_budget), threads=int(p.threads),
        train_trunk=bool(p.train_trunk), log_dir=str(od / "omnisafe"), cost_window=n_ep, log=log,
        on_best=save, on_eval=dump)
    ev = validate(net)
    dump(hist, ev, info["best_epoch"], info["seconds"])
    log(f"seed {seed}: best fine-tuned epoch {info['best_epoch']}, val AUC {ev['auc']:.4f} (BC {ck['val_auc']:.4f}), "
        f"{info['seconds']:.0f} s")
    logf.close()


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("round", "ingest", "build", "finetune", "report"):
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd in ("round", "ingest"):
        import s06_cache as s6
        r = rest.pop(0)
        cfg = live_cfg(rest)
        over = [f"cache.splits=[{cfg.live.split}]", f"cache.work={cfg.live.work}", f"cache.out={cfg.live.cache_out}",
                f"cache.round_prefix={cfg.live.round_prefix}"]
        return s6.main([cmd, r] + over + rest)
    opts = {k[2:]: v for k, v in (x.split("=", 1) for x in rest if x.startswith("--"))}
    rest = [x for x in rest if not x.startswith("--")]
    cfg = live_cfg(rest)
    if cmd == "build":
        return cmd_build(cfg)
    if cmd == "finetune":
        return cmd_finetune(cfg, int(opts.get("seed", 0)), opts.get("tag", "final"))
    from s12_report import report
    return report(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
