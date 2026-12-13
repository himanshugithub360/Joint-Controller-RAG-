# ====================================================================================================
# Stage 14: Evaluation runs and experiments
# Source: scripts/s14_eval.py (reference copy; the code that runs is the original)
# Role in this stage: Trains the E2/E4 variants, freezes the code, runs every method on the 7 test sets.
# ====================================================================================================

"""Stage 14: evaluation runs and experiments on the held-out test sets.

    python scripts/s14_eval.py train --variant=no_budget --seed=0     # E2 / E4 behaviour-cloning variants
    python scripts/s14_eval.py ppo --variant=fixed_penalty --seed=0   # E4 PPO variants (fixed_penalty, scratch)
    python scripts/s14_eval.py freeze                                 # code + checkpoint manifest; test needs it
    python scripts/s14_eval.py test [--group=main|variants|ppo|recost]  # per-question rows on the 7 test sets
    python scripts/s14_eval.py traces                                 # E7: 30 decision traces
    python scripts/s14_eval.py report                                 # reports/STAGE_14_REPORT.md, reports/stage14/

Every variant is trained and chosen on the training pool and the validation split only, exactly as in
Stages 10-13; the test sets are read by `test` alone, after `freeze`. `test` refuses to run when the
code, configs or prompts differ from the frozen manifest (plan: "once test runs start, no change to
code, prompts or checkpoints"); every checkpoint it reads is hashed into the run's manifest.

Rows: budgetrag.eval.run (plan format). Outputs: data/stage14/eval/<view>/<dataset>.csv.gz (one file per
dataset and price view, every method, budget and seed) and data/stage14/eval/rows.parquet.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budgetrag.baselines import ConfidenceStop, PlanPolicy, RestrictedMask, episodes  # noqa: E402
from budgetrag.baselines import routellm as rl  # noqa: E402
from budgetrag.config import load_config, repo_path, save_run_config  # noqa: E402
from budgetrag.controller import ControllerNet  # noqa: E402
from budgetrag.controller.bc import greedy_policy  # noqa: E402
from budgetrag.controller.variants import load_variant, make_net, no_mask_table, obs_columns  # noqa: E402
from budgetrag.env import RandomPolicy, load_mask  # noqa: E402
from budgetrag.env.arrays import load_split  # noqa: E402
from budgetrag.env.sim import rollout  # noqa: E402
from budgetrag.eval.curves import auc, fixed_strategies  # noqa: E402
from budgetrag.eval.run import ROW_COLS, oracle_rows, path_stats, rows_from_rollout, run_policy  # noqa: E402
from s10_bc import load_data, set_data  # noqa: E402
from s13_baselines import answer_logprob, classifier_depth, node_plan, question_emb  # noqa: E402

GROUPS = ("query", "complexity", "evidence", "confidence", "progress")
BC_ABLATIONS = ["no_budget"] + [f"no_{g}" for g in GROUPS] + ["separate_trunk", "no_mask"]
PPO_VARIANTS = {"fixed_penalty": "PPO with a fixed cost penalty (lambda held at 0.1) instead of the Lagrangian",
                "scratch": "PPO-Lagrangian from a random network (no behaviour-cloning warm start)"}
FIXED_PENALTY = 0.1
EXTRA_MULTS = [0.35, 16.0]            # E2: outside the training range U[0.5, 12]
VIEWS = ("primary", "secondary", "gpu")
AGENT_NAME = {"R3P": "3B PPO", "R3G": "3B GRPO", "R7P": "7B PPO", "R7G": "7B GRPO"}
AGENT_TP = {"R3P": 1, "R3G": 1, "R7P": 2, "R7G": 2}
FROZEN = ["src", "scripts", "configs"]          # everything that can change a row (prompts are under configs/)
NOT_FROZEN = {"scripts/s14_report.py"}           # tables and wording only: it reads the rows, never writes them


def out_dir(cfg) -> Path:
    p = repo_path(cfg.paths.data) / "stage14"
    p.mkdir(parents=True, exist_ok=True)
    return p


def c_ref_view(cfg, view: str) -> float:
    b5 = json.loads((repo_path(cfg.paths.reports) / "stage5" / "budgets.json").read_text(encoding="utf-8"))
    return float(b5[view]["c_ref"])


def test_mults(cfg) -> list[float]:
    return [float(m) for m in cfg.cost.test_budgets]


def test_splits(cfg) -> list[str]:
    return [s for s in cfg.cache.splits if str(s).startswith("test_")]


def arr(cfg, split: str, view: str = "primary", answers: bool = False):
    return load_split(cfg, split, view, keep_answers=answers, features=True)


# ---- E2 / E4: behaviour-cloning variants (train pool + validation only) ----------------------------

def variant_spec(variant: str, feature_names, base_mask):
    """-> (net kind, dropped observation columns, mask, budget multiples to train/validate on or None)."""
    cols = obs_columns(feature_names)
    if variant == "no_budget":
        return "shared", cols["budget"], base_mask, None
    if variant.startswith("no_") and variant[3:] in GROUPS:
        return "shared", cols[variant[3:]], base_mask, None
    if variant == "separate_trunk":
        return "separate", [], base_mask, None
    if variant == "no_mask":
        return "shared", [], no_mask_table(base_mask), None
    if variant.startswith("budget_"):
        return "shared", [], base_mask, [float(variant[7:])]
    raise SystemExit(f"unknown variant {variant}")


def hard_eval(net, a, mask, cr: float, mults) -> dict:
    """Greedy episodes; F1 as run and with over-budget answers scored 0."""
    Q = len(a.qids)
    q = np.tile(np.arange(Q), len(mults))
    b = np.repeat(np.asarray(mults, dtype=float) * cr, Q)
    r = rollout(a, mask, cr, greedy_policy(net.eval()), q, b)
    f1 = r["f1"].reshape(len(mults), Q)
    hard = np.where(r["over"], 0.0, r["f1"]).reshape(len(mults), Q)
    return {"f1": f1.mean(1).tolist(), "f1_hard": hard.mean(1).tolist(), "over": float(r["over"].mean()),
            "cost": (r["cost"].reshape(len(mults), Q).mean(1) / cr).tolist(),
            "auc": auc(mults, f1.mean(1)), "auc_hard": auc(mults, hard.mean(1))}


def train_data(cfg, kind: str, mask, cr: float, budget_mults):
    """The Stage 10 labels (set-valued, the Stage 7 budget draws) with this mask, or at one fixed budget."""
    od = out_dir(cfg) / "train"
    od.mkdir(parents=True, exist_ok=True)
    if kind == "standard":
        return load_data(repo_path(cfg.bc.out) / "bc_train.npz")
    f = od / f"data_{kind}.npz"
    if f.exists():
        return load_data(f)
    from s10_bc import save_data
    tr = arr(cfg, "train_pool")
    if budget_mults is not None:
        draws = [np.full(len(tr.qids), m * cr) for m in budget_mults]
    else:
        lab = pd.read_parquet(repo_path(cfg.env.outputs) / "oracle_train_pool.parquet")
        qi = pd.Index(tr.qids).get_indexer(lab.qid)
        draws = []
        for dr in sorted(lab.draw.unique()):
            x = lab[lab.draw == dr]
            b = np.full(len(tr.qids), np.nan)
            b[qi[x.index]] = x.budget.to_numpy()
            draws.append(b)
    d = set_data(tr, mask, cr, draws)
    save_data(f, d)
    return d


def cmd_train(cfg, variant: str, seed: int) -> None:
    from budgetrag.controller.bc import train
    torch.set_num_threads(int(cfg.bc.threads))
    t0 = time.time()
    od = out_dir(cfg) / "train"
    od.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, od)
    base, cr = load_mask(cfg, str(cfg.env.view)), c_ref_view(cfg, str(cfg.env.view))
    va = arr(cfg, str(cfg.bc.val_split))
    kind, drop, mask, bm = variant_spec(variant, va.meta["feature_names"], base)
    ms = bm or test_mults(cfg)
    dkind = "no_mask" if variant == "no_mask" else (variant if bm else "standard")
    d = train_data(cfg, dkind, mask, cr, bm)
    obs_dim = int(d.obs.shape[1])
    hard = variant == "no_mask"           # without the mask, select on F1 with over-budget answers scored 0

    def validate(net):
        ev = hard_eval(net, va, mask, cr, ms)
        return {"auc": ev["auc_hard"] if hard else ev["auc"], "val_f1": ev["f1"], "val_f1_hard": ev["f1_hard"],
                "val_over": ev["over"]}

    print(f"{variant} seed {seed}: net {kind}, {len(drop)} dropped columns, mask {mask.source}, "
          f"budgets {ms}, {len(d):,} labelled states", flush=True)
    net, hist, best = train(d, seed, lr=float(cfg.bc.lr), batch=int(cfg.bc.batch), epochs=int(cfg.bc.epochs),
                            clip=float(cfg.bc.grad_clip), weight_decay=float(cfg.bc.weight_decay),
                            dropout=float(cfg.bc.dropout), set_loss=str(cfg.bc.set_loss),
                            patience=cfg.bc.get("patience"), validate=validate,
                            net_fn=lambda dim, p: make_net(kind, dim, drop, p))
    ev = hard_eval(net, va, mask, cr, ms)
    torch.save({"state_dict": net.state_dict(), "obs_dim": obs_dim, "net": kind, "drop_cols": list(drop),
                "variant": variant, "seed": seed, "mults": ms, "no_mask": variant == "no_mask", "best_epoch": best,
                "val_auc": ev["auc_hard"] if hard else ev["auc"]}, od / f"{variant}_seed{seed}.pt")
    (od / f"{variant}_history_seed{seed}.json").write_text(json.dumps(
        {"variant": variant, "seed": seed, "best_epoch": best, "history": hist, "final": ev, "states": len(d),
         "seconds": round(time.time() - t0, 1)}, indent=1, default=float), encoding="utf-8")
    print(f"{variant} seed {seed}: best epoch {best}, val AUC {ev['auc']:.4f} (hard {ev['auc_hard']:.4f}), "
          f"over {ev['over']:.4f}, {time.time() - t0:.0f} s", flush=True)


# ---- E4: PPO variants -------------------------------------------------------------------------------

def cmd_ppo(cfg, variant: str, seed: int) -> None:
    from budgetrag.controller.bc import evaluate
    from budgetrag.controller.ppo_lag import run
    if variant not in PPO_VARIANTS:
        raise SystemExit(f"variant must be one of {list(PPO_VARIANTS)}")
    p = cfg.ppo
    torch.set_num_threads(int(p.threads))
    od = out_dir(cfg) / "ppo" / variant
    od.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, od)
    a, va = arr(cfg, "train_pool"), arr(cfg, str(p.val_split))
    m, cr, ms = load_mask(cfg, str(cfg.env.view)), c_ref_view(cfg, str(cfg.env.view)), test_mults(cfg)
    if variant == "scratch":
        torch.manual_seed(seed)
        state, trunk, lagrange = ControllerNet(obs_dim=84).state_dict(), True, None
    else:
        ck = torch.load(repo_path(p.bc_dir) / f"bc_seed{seed}.pt", map_location="cpu", weights_only=False)
        state, trunk = ck["state_dict"], bool(p.train_trunk)
        lagrange = {"cost_limit": float(p.beta), "lagrangian_multiplier_init": FIXED_PENALTY, "lambda_lr": 0.0}
    logf = open(od / f"log_seed{seed}.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    def validate(net):
        ev = evaluate(net, va, m, cr, ms)
        return {"auc": ev["auc"], "val_f1": [x["f1"] for x in ev["budgets"]], "val_over": ev["over"]}

    def save(net, best_epoch, ev):
        torch.save({"state_dict": net.state_dict(), "obs_dim": 84, "seed": seed, "variant": variant,
                    "best_epoch": best_epoch, "val_auc": ev["auc"]}, od / f"ppo_seed{seed}.pt")

    log(f"{variant} seed {seed}: {PPO_VARIANTS[variant]}; {p.epochs} epochs x {p.steps_per_epoch} steps, "
        f"train_trunk {trunk}, lagrange {lagrange}")
    net, hist, info = run(
        a, m, cr, state, seed, algo=str(p.algo), beta=float(p.beta), actor_lr=float(p.actor_lr),
        critic_lr=float(p.critic_lr), num_envs=int(p.num_envs), steps_per_epoch=int(p.steps_per_epoch),
        epochs=int(p.epochs), update_iters=int(p.update_iters), batch=int(p.batch), clip=float(p.clip),
        gamma=float(p.gamma), lam=float(p.gae_lambda), entropy=tuple(float(x) for x in p.entropy),
        critic_warmup=int(p.critic_warmup), max_grad_norm=float(p.max_grad_norm), eval_every=int(p.eval_every),
        validate=validate, train_range=tuple(float(x) for x in cfg.cost.train_budget), threads=int(p.threads),
        train_trunk=trunk, obs_noise=float(p.obs_noise), log_dir=str(od / "omnisafe"), log=log, lagrange=lagrange,
        on_best=save)
    ev = evaluate(net, va, m, cr, ms)
    save(net, info["best_epoch"], ev)
    (od / f"history_seed{seed}.json").write_text(json.dumps(
        {"variant": variant, "seed": seed, "best_epoch": info["best_epoch"], "seconds": info["seconds"], "final": ev,
         "history": hist}, indent=1, default=float), encoding="utf-8")
    log(f"{variant} seed {seed}: best epoch {info['best_epoch']}, val AUC {ev['auc']:.4f}, {info['seconds']:.0f} s")
    logf.close()


# ---- freeze -------------------------------------------------------------------------------------------

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash() -> dict:
    root = repo_path(".")
    files = sorted(f for d in FROZEN for f in (root / d).rglob("*")
                   if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"
                   and str(f.relative_to(root)).replace("\\", "/") not in NOT_FROZEN)
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(root)).replace("\\", "/").encode())
        h.update(sha(f).encode())
    return {"files": len(files), "sha256": h.hexdigest()}


def git_head() -> dict:
    root = repo_path(".")
    run = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"commit": run("rev-parse", "HEAD"), "dirty": [x for x in run("status", "--porcelain").splitlines() if x]}


def cmd_freeze(cfg) -> None:
    f = out_dir(cfg) / "freeze.json"
    man = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "code": code_hash(), "git": git_head()}
    f.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))


def check_frozen(cfg) -> dict:
    f = out_dir(cfg) / "freeze.json"
    if not f.exists():
        raise SystemExit("run `s14_eval.py freeze` first: test runs need the frozen code manifest")
    man = json.loads(f.read_text(encoding="utf-8"))
    now = code_hash()
    if now["sha256"] != man["code"]["sha256"]:
        raise SystemExit("code, configs or prompts changed since freeze.json; a fix means re-freezing and re-running "
                         "every affected method (plan Stage 14)")
    return man


# ---- methods on a test split ---------------------------------------------------------------------------

def load_ck(path: Path) -> tuple[dict, torch.nn.Module]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck, load_variant(ck)


class Ctx:
    """Everything one test split's runs share."""

    def __init__(self, cfg, split: str, view: str, qmeta: pd.DataFrame):
        self.cfg, self.split, self.view = cfg, split, view
        self.a = arr(cfg, split, view, answers=True)
        self.cr = c_ref_view(cfg, view)
        self.mask = load_mask(cfg, view)
        self.ds = qmeta.dataset
        cols = ["qid", "path", "tier", "model", "n_in", "n_out", "gpu_s"]
        frame = pd.concat([pd.read_parquet(f, columns=cols) for f in
                           sorted((repo_path(cfg.cache.out) / split).glob("shard_*.parquet"))], ignore_index=True)
        self.st = path_stats(cfg, self.a, frame)
        self.ret_s = float(cfg.cost.retrieval_s)

    def run(self, policy, mults, method, mid, family, seed=0, mask=None, rollout_seed=0) -> pd.DataFrame:
        return run_policy(self.a, mask or self.mask, self.cr, policy, mults, self.st, self.ds, self.ret_s,
                          method=method, mid=mid, family=family, seed=seed, rollout_seed=rollout_seed)


def baseline_configs(cfg, view: str):
    """B1-B8 configurations as factories ctx-arrays -> policy (or a cascade spec), as Stage 13 built them.
    RouteLLM's router (data/stage13/routellm_mf.pt) and the fixed node come from Stage 13 (train pool)."""
    s13 = repo_path(cfg.paths.data) / "stage13"
    fx = json.loads((s13 / "fixed_node.json").read_text(encoding="utf-8"))
    ck_mf = torch.load(s13 / "routellm_mf.pt", map_location="cpu", weights_only=False)
    tr = arr(cfg, "train_pool", view)
    nK, T = len(tr.k_choices), len(tr.tiers)
    D, KI = int(fx["depth"]), tr.k_choices.index(int(fx["k"]))
    bn = tr.paths.index(fx["path"])
    memo = {}

    def per_q(a, key, fn):
        k = (id(a), key)
        if k not in memo:
            memo[k] = fn(a)
        return memo[k]

    def depth_of(a):
        return per_q(a, "depth", lambda x: classifier_depth(cfg, x))

    def router(a):
        return per_q(a, "mf", lambda x: rl.scores(ck_mf, question_emb(cfg, x)))

    fams = {"B1": {}, "B2": {}, "B3": {}, "B4": {}, "B5": {}, "B6": {}, "B7": {}, "B8": {}}
    for bid, name, n, t in fixed_strategies(tr):
        d, k = node_plan(tr, n)
        fams[bid][name] = lambda a, d=d, k=k, t=t: PlanPolicy(d, k, t, len(a.qids))
    for k in range(nK):
        for t in range(T):
            fams["B4"][f"K={tr.k_choices[k]} {tr.tiers[t]}"] = (
                lambda a, k=k, t=t: PlanPolicy(depth_of(a), k, t, len(a.qids)))
    tl = tr.tent_logprob[:, tr.depth < tr.max_depth].ravel()
    for tau in np.quantile(tl, np.linspace(0.025, 0.975, 20)):
        for k in range(nK):
            for t in range(T):
                fams["B5"][f"tau={tau:.3f} K={tr.k_choices[k]} {tr.tiers[t]}"] = (
                    lambda a, tau=tau, k=k, t=t: ConfidenceStop(tau, k, t))
    alphas = np.linspace(0.025, 0.975, 20)
    for al in alphas:
        fams["B6"][f"alpha={al:.3f}"] = lambda a, al=al: PlanPolicy(D, KI, rl.route(router(a), al), len(a.qids))
        for k in range(nK):
            fams["B8"][f"alpha={al:.3f} K={tr.k_choices[k]}"] = (
                lambda a, al=al, k=k: PlanPolicy(depth_of(a), k, rl.route(router(a), al), len(a.qids)))
    lp_tr = answer_logprob(cfg, tr)
    grid = [np.quantile(lp_tr[:, bn, t][np.isfinite(lp_tr[:, bn, t])], np.linspace(0.025, 0.975, 20))
            for t in range(T - 1)]
    for t1 in grid[0]:
        for t2 in grid[1]:
            fams["B7"][f"tau_S={t1:.3f} tau_M={t2:.3f}"] = ("cascade", (float(t1), float(t2)))
    return tr, fams, (D, KI, bn)


def cascade_rows(cx: Ctx, D, KI, taus, mults, lp) -> pd.DataFrame:
    """B7 rows: the cascade's final answer, its total cost and the tokens / calls of every tier it called."""
    a, m, cr = cx.a, cx.mask, cx.cr
    Q, T = len(a.qids), len(a.tiers)
    q = np.tile(np.arange(Q), len(mults))
    b = np.repeat(np.asarray(mults, dtype=float) * cr, Q)
    r = rollout(a, m, cr, PlanPolicy(D, KI, 0, Q), q, b)
    node, tier, cost = r["node"].copy(), r["tier"].copy(), r["cost"].copy()
    d = a.depth[node]
    extra_in, extra_out, extra_wall, extra_calls = (np.zeros(len(q)) for _ in range(4))
    live = np.ones(len(q), dtype=bool)
    for t in range(1, T):
        prev = tier
        conf = lp[q, node, prev] >= taus[t - 1]
        afford = m.ans[np.clip(d, 0, m.max_depth), t] <= b - cost
        go = live & (prev == t - 1) & ~conf & afford
        extra_in += np.where(go, cx.st.a_in[q, node, prev], 0)
        extra_out += np.where(go, cx.st.a_out[q, node, prev], 0)
        extra_wall += np.where(go, cx.st.a_wall[q, node, prev], 0)
        extra_calls += go
        cost = np.where(go, cost + a.ans_cost[q, node, t], cost)
        tier = np.where(go, t, tier)
        live = go
    rr = dict(r, node=node, tier=tier, cost=cost, f1=a.f1[q, node, tier].astype(float), over=cost > b * (1 + 1e-9))
    df = rows_from_rollout(a, cx.st, rr, cr, method="B7 FrugalGPT cascade", mid="B7", family="baseline", seed=0,
                           dataset=cx.ds, retrieval_s=cx.ret_s)
    df["n_in"] += extra_in.astype(np.int64)
    df["n_out"] += extra_out.astype(np.int64)
    df["calls"] += extra_calls.astype(np.int64)
    df["latency_ms"] += 1000.0 * extra_wall
    return df


def select(cfg, tr, fams, view: str, mults, extra=None) -> dict:
    """{bid: {mult: config}}: best train-pool F1 per budget (ties: cheaper), as Stage 13 (cached per view)."""
    f = out_dir(cfg) / f"selection_{view}.json"
    if f.exists():
        got = json.loads(f.read_text(encoding="utf-8"))
        if all(str(float(m)) in got[b] for b in fams for m in mults):
            return {b: {float(k): v for k, v in x.items()} for b, x in got.items()}
    m, cr = load_mask(cfg, view), c_ref_view(cfg, view)
    lp_tr = extra
    out = {}
    for bid, cfgs in fams.items():
        score = {}
        for name, fac in cfgs.items():
            if isinstance(fac, tuple):
                from budgetrag.baselines import cascade_frame
                D, KI, _ = extra["node"]
                df = cascade_frame(tr, m, cr, lp_tr["lp"], D, KI, fac[1], mults)
            else:
                df = episodes(tr, m, cr, fac(tr), mults)
            g = df.groupby("mult")
            score[name] = (g.f1.mean(), g.cost.mean())
        out[bid] = {}
        for mm in mults:
            best = max(score, key=lambda k: (round(score[k][0][float(mm)], 9), -score[k][1][float(mm)]))
            out[bid][float(mm)] = {"config": best, "train_f1": float(score[best][0][float(mm)])}
        print(f"  {view} {bid}: " + ", ".join(f"{k:g}: {v['config']}" for k, v in out[bid].items()), flush=True)
    f.write_text(json.dumps({b: {str(k): v for k, v in x.items()} for b, x in out.items()}, indent=1), encoding="utf-8")
    return out


def agent_rows(cfg, split: str, mults, ds: pd.Series) -> pd.DataFrame | None:
    p = repo_path(cfg.agents.searchr1.work) / "trajectories.parquet"
    if not p.exists():
        return None
    t = pd.read_parquet(p)
    t = t[t.split == split]
    if t.empty:
        return None
    parts = []
    ret_s = float(cfg.cost.retrieval_s)
    for ag, d in t.groupby("agent"):
        lat = 1000.0 * (d.gpu_s.to_numpy() / AGENT_TP[ag] + ret_s * d.searches.to_numpy())
        for m in mults:
            over = d.cost_cref.to_numpy() > m * (1 + 1e-9)
            parts.append(pd.DataFrame({
                "method": f"B12 Search-R1 {AGENT_NAME[ag]}", "id": "B12", "family": "agent", "seed": 0, "split": split,
                "dataset": ds.reindex(d.qid).to_numpy(), "qid": d.qid.to_numpy(), "budget": float(m),
                "answer": d.answer.to_numpy(), "em": d.em.to_numpy(dtype=float), "f1": d.f1.to_numpy(dtype=float),
                "f1_hard": np.where(over, 0.0, d.f1.to_numpy(dtype=float)), "depth": d.searches.to_numpy(),
                "searches": d.searches.to_numpy(), "path": None, "tier": ag, "cost": d.cost_cref.to_numpy(),
                "n_in": d.n_in.to_numpy(), "n_out": d.n_out.to_numpy(), "calls": d.turns.to_numpy(),
                "latency_ms": lat, "violated": over}))
    return pd.concat(parts, ignore_index=True)[ROW_COLS]


def ckpts(cfg) -> dict[str, list[Path]]:
    rep, d14 = repo_path(cfg.paths.reports), out_dir(cfg)
    seeds = [int(s) for s in cfg.seeds.train]
    out = {"ours": [rep / "stage12" / f"final_seed{s}.pt" for s in seeds],
           "bc": [rep / "stage10" / f"bc_seed{s}.pt" for s in seeds],
           "ppo": [rep / "stage11" / f"ppo_seed{s}.pt" for s in seeds]}
    for v in ("tier_S", "tier_M", "tier_L", "depth"):
        out[v] = [rep / "stage13" / f"{v}_seed{s}.pt" for s in seeds]
    for v in BC_ABLATIONS + [f"budget_{m:g}" for m in test_mults(cfg)]:
        out[v] = [d14 / "train" / f"{v}_seed{s}.pt" for s in seeds]
    for v in PPO_VARIANTS:
        out[f"ppo_{v}"] = [d14 / "ppo" / v / f"ppo_seed{s}.pt" for s in seeds]
    return out


def restricted_mask(cfg, variant: str, base):
    if variant.startswith("tier_"):
        return RestrictedMask(base, tier=list(cfg.models.tiers).index(variant[5:]))
    fx = json.loads((repo_path(cfg.paths.data) / "stage13" / "fixed_node.json").read_text(encoding="utf-8"))
    return RestrictedMask(base, depth=int(fx["depth"]), k=list(cfg.retrieval.K_choices).index(int(fx["k"])))


def nets_rows(cx: Ctx, paths: list[Path], mults, method: str, mid: str, family: str, mask=None,
              used: dict | None = None) -> list[pd.DataFrame]:
    out = []
    for p in paths:
        if not p.exists():
            raise SystemExit(f"missing checkpoint {p}")
        ck, net = load_ck(p)
        if used is not None:
            used[str(p.relative_to(repo_path(".")))] = sha(p)
        mk = mask or (no_mask_table(cx.mask) if ck.get("no_mask") else cx.mask)
        out.append(cx.run(greedy_policy(net), mults, method, mid, family, seed=int(ck.get("seed", 0)), mask=mk))
    return out


def run_group(cfg, group: str, view: str, qmeta: pd.DataFrame, used: dict) -> pd.DataFrame:
    tm = test_mults(cfg)
    allm = sorted(set(tm + EXTRA_MULTS))
    ck = ckpts(cfg)
    if group in ("main", "recost"):
        tr, fams, node = baseline_configs(cfg, view)
        lp_tr = answer_logprob(cfg, tr) if view == "primary" else None
        mults_sel = allm if group == "main" else tm
        sel = select(cfg, tr, fams, view, mults_sel, extra={"lp": answer_logprob(cfg, tr), "node": node})
        del lp_tr
    parts = []
    for split in test_splits(cfg):
        t0 = time.time()
        cx = Ctx(cfg, split, view, qmeta)
        rows = []
        if group in ("main", "recost"):
            ms = allm if group == "main" else tm
            ours = nets_rows(cx, ck["ours"], ms, "Ours (Stage 12 final)", "ours", "ours", used=used)
            rows += ours
            rows.append(oracle_rows(cx.a, cx.cr, ms, cx.st, cx.ds, cx.ret_s))
            # B1-B3 every fixed strategy (test budgets), then B1-B8 with the train-pool choice per budget
            if group == "main":
                for bid, name, n, t in fixed_strategies(cx.a):
                    d, k = node_plan(cx.a, n)
                    rows.append(cx.run(PlanPolicy(d, k, t, len(cx.a.qids)), tm, name, bid, "fixed strategy"))
            lp = answer_logprob(cfg, cx.a)
            D, KI, _ = node
            for bid, cfgs in fams.items():
                for m in ms:
                    name = sel[bid][float(m)]["config"]
                    fac = cfgs[name]
                    if isinstance(fac, tuple):
                        df = cascade_rows(cx, D, KI, fac[1], [m], lp)
                    else:
                        df = cx.run(fac(cx.a), [m], "", bid, "baseline")
                    df["method"] = {"B1": "B1 no retrieval", "B2": "B2 single-step", "B3": "B3 fixed 3-step",
                                    "B4": "B4 Adaptive-RAG classifier depth", "B5": "B5 confidence stop",
                                    "B6": "B6 RouteLLM mf tier router", "B7": "B7 FrugalGPT cascade",
                                    "B8": "B8 classifier depth + RouteLLM tier"}[bid] + " (chosen per budget)"
                    rows.append(df)
            if group == "main":
                for v in ("tier_S", "tier_M", "tier_L", "depth"):
                    rm = restricted_mask(cfg, v, cx.mask)
                    bid = "B10" if v == "depth" else "B9"
                    rows += nets_rows(cx, ck[v], tm, f"{bid} ours, {rm.describe()}", bid, "ours (restricted)",
                                      mask=rm, used=used)
                # B11: random actions at our mean cost on this split, per budget
                target = pd.concat(ours).query("budget in @tm").groupby("budget").cost.mean()
                nK = len(cx.a.k_choices)
                for m in tm:
                    def cost_at(p):
                        return float(np.mean([episodes(cx.a, cx.mask, cx.cr, RandomPolicy(nK, p), [m], seed=s).cost.mean()
                                              for s in cfg.seeds.train]))
                    lo, hi = 0.0, 1.0
                    for _ in range(25):
                        mid = (lo + hi) / 2
                        lo, hi = (mid, hi) if cost_at(mid) > target[m] else (lo, mid)
                    for s in [int(x) for x in cfg.seeds.train]:
                        rows.append(cx.run(RandomPolicy(nK, (lo + hi) / 2), [m], "B11 random at matched cost", "B11",
                                           "baseline", seed=s, rollout_seed=s))
                ag = agent_rows(cfg, split, tm, cx.ds)
                if ag is not None:
                    rows.append(ag)
        elif group == "variants":
            rows += nets_rows(cx, ck["bc"], tm, "E4 behaviour cloning only (no Stage 11-12)", "E4", "ablation", used=used)
            rows += nets_rows(cx, ck["ppo"], tm, "E4 PPO-Lagrangian, Stage 11 (no Stage 12)", "E4", "ablation", used=used)
            for v in BC_ABLATIONS:
                rows += nets_rows(cx, ck[v], tm, f"E4 {v.replace('_', ' ')}", "E4", "ablation", used=used)
            for m in tm:
                rows += nets_rows(cx, ck[f"budget_{m:g}"], [m], f"E2 fixed-budget policy ({m:g} x c_ref)", "E2",
                                  "fixed-budget", used=used)
        elif group == "ppo":
            for v in PPO_VARIANTS:
                rows += nets_rows(cx, ck[f"ppo_{v}"], tm, f"E4 {v.replace('_', ' ')}", "E4", "ablation", used=used)
        df = pd.concat(rows, ignore_index=True)
        df["view"] = view
        parts.append(df)
        print(f"  {group} {view} {split}: {len(df):,} rows, {df.method.nunique()} methods, {time.time() - t0:.0f} s",
              flush=True)
    return pd.concat(parts, ignore_index=True)


def cmd_test(cfg, group: str) -> None:
    man = check_frozen(cfg)
    t0 = time.time()
    od = out_dir(cfg) / "eval"
    od.mkdir(parents=True, exist_ok=True)
    qmeta = pd.read_parquet(repo_path(cfg.paths.questions), columns=["qid", "dataset", "hops"]).set_index("qid")
    used: dict = {}
    views = ["secondary", "gpu"] if group == "recost" else ["primary"]
    df = pd.concat([run_group(cfg, group, v, qmeta, used) for v in views], ignore_index=True)
    df.to_parquet(od / f"rows_{group}.parquet", index=False)
    for (view, ds), x in df.groupby(["view", "dataset"]):
        (od / view).mkdir(exist_ok=True)
        x.drop(columns="view").to_csv(od / view / f"{ds}__{group}.csv.gz", index=False, compression="gzip")
    run_man = {"group": group, "frozen": man, "code_now": code_hash(), "checkpoints": used, "rows": len(df),
               "methods": sorted(df.method.unique()), "seconds": round(time.time() - t0, 1)}
    (od / f"manifest_{group}.json").write_text(json.dumps(run_man, indent=1), encoding="utf-8")
    print(f"{group}: {len(df):,} rows, {df.method.nunique()} methods, {time.time() - t0:.0f} s")


def main(argv: list[str]) -> None:
    cmds = ("train", "ppo", "freeze", "test", "traces", "report")
    if not argv or argv[0] not in cmds:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    opts = {k[2:]: v for k, v in (x.split("=", 1) for x in rest if x.startswith("--"))}
    cfg = load_config([x for x in rest if not x.startswith("--")])
    if cmd == "train":
        return cmd_train(cfg, opts["variant"], int(opts.get("seed", 0)))
    if cmd == "ppo":
        return cmd_ppo(cfg, opts["variant"], int(opts.get("seed", 0)))
    if cmd == "freeze":
        return cmd_freeze(cfg)
    if cmd == "test":
        return cmd_test(cfg, opts.get("group", "main"))
    from s14_report import report, traces
    return traces(cfg) if cmd == "traces" else report(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
