# ====================================================================================================
# Stage 18: Value-model controller (post-freeze)
# Source: scripts/s18_value.py (reference copy; the code that runs is the original)
# Role in this stage: Outcome predictor and planner: predicts every reachable outcome from transferable features, plans within the budget; knobs on validation, one frozen test run.
# ====================================================================================================

"""Stage 18 (after the Stage 14 and 17 freezes): a value-model controller (step 5 of the improvement plan).

    python scripts/s18_value.py train --seed=0     # outcome predictor, seeds 0..4 (new model, so seeds are fresh)
    python scripts/s18_value.py tune               # cost-estimate level and retrieval margin, on validation
    python scripts/s18_value.py freeze
    python scripts/s18_value.py test               # one run on the 7 test sets (refuses if anything changed)

Idea. The outcome cache holds the F1 of every tier at every node of every question, so the controller does
not have to learn from imitation or reward: it can learn to *predict outcomes* and plan with the predictions.

  Predictor. From a node's 18 transferable features (complexity, evidence, confidence, progress; no question
  embedding, which lets a network memorise training questions, and no budget, which does not change an
  answer's F1) an MLP predicts the F1 of each of the 3 tiers at each node reachable from it: the node itself
  and its descendants, one slot per RETRIEVE-suffix (1 + 2 + 4 + 8 = 15 suffixes x 3 tiers = 45 outputs;
  suffixes deeper than the tree are masked). Trained by squared error on the training pool, early-stopped on
  validation loss.
  Planner. At every step: each plan (a suffix, then a tier) gets a cost estimate from per-depth action-cost
  statistics of the training pool; plans whose estimate exceeds the budget left are dropped; the first action
  of the plan with the highest predicted F1 is taken (RETRIEVE only if its best plan beats answering now by a
  margin delta); then it replans. The simulator's action mask still applies (an action it forbids is skipped).
  Two global knobs, chosen on validation: the cost statistic (mean, 75th, 90th or 95th percentile) and delta.

Rule fixed before the test run: Stage 18 is reported as the new primary method only if its validation AUC
(mean of five seeds) is above Stage 17's (0.449); either way the test sets are run once and reported.
Outputs: data/stage18/, reports/stage18/.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s14_eval as E  # noqa: E402
from budgetrag.config import load_config, repo_path  # noqa: E402
from budgetrag.controller.variants import obs_columns  # noqa: E402
from budgetrag.env import load_mask  # noqa: E402
from budgetrag.env.sim import rollout  # noqa: E402
from budgetrag.eval.curves import auc  # noqa: E402
from budgetrag.eval.stats import holm, paired_bootstrap, seed_ci  # noqa: E402
from s17_improve import per_question  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
GROUPS_IN = ["complexity", "evidence", "confidence", "progress"]
STATS = ["mean", "q75", "q90", "q95"]
DELTAS = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05]
S17_VAL = 0.449
FROZEN_FILES = ["scripts/s18_value.py", "scripts/s17_improve.py", "scripts/s14_eval.py", "scripts/s10_bc.py",
                "scripts/s13_baselines.py"]
FROZEN_DIRS = ["src", "configs"]
COMPARE = {"B5": "B5 confidence stop (chosen per budget)", "Stage 12": "Ours (Stage 12 final)"}
# every RETRIEVE-suffix (K indices), shortest first: (), (0,), (1,), (0,0), ...
SUFFIXES = [s for L in range(4) for s in itertools.product(range(2), repeat=L)]
NS, T = len(SUFFIXES), 3


def out(cfg) -> Path:
    p = repo_path(cfg.paths.data) / "stage18"
    p.mkdir(parents=True, exist_ok=True)
    return p


def in_cols(a) -> list[int]:
    cols = obs_columns(a.meta["feature_names"])
    return sorted(c for g in GROUPS_IN for c in cols[g])


def descendants(a) -> np.ndarray:
    """desc[n, s] = node reached from n by suffix s, -1 if deeper than the tree."""
    N = len(a.paths)
    d = np.full((N, NS), -1, dtype=np.int64)
    for n in range(N):
        for j, s in enumerate(SUFFIXES):
            x = n
            for k in s:
                x = a.child[x, k] if x >= 0 else -1
            d[n, j] = x if (x >= 0 and a.depth[n] + len(s) <= a.max_depth) else -1
    return d


def tensors(a):
    """X (Q*N, 18), Y (Q*N, 45), M (Q*N, 45) valid-target mask."""
    Q, N = len(a.qids), len(a.paths)
    desc = descendants(a)
    X = a.features[:, :, in_cols(a)].reshape(Q * N, -1)
    tgt = a.f1[:, np.maximum(desc, 0), :]                    # (Q, N, NS, T)
    valid = np.broadcast_to((desc >= 0)[None, :, :, None], tgt.shape)
    return (torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(tgt.reshape(Q * N, NS * T), dtype=torch.float32),
            torch.as_tensor(np.ascontiguousarray(valid).reshape(Q * N, NS * T), dtype=torch.float32))


class Predictor(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
                               nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
                               nn.Linear(hidden, NS * T))

    def forward(self, x):
        return torch.sigmoid(self.f(x))


def masked_mse(p, y, m):
    return ((p - y) ** 2 * m).sum() / m.sum()


def cmd_train(cfg, seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(cfg.bc.threads))
    t0 = time.time()
    tr, va = E.arr(cfg, "train_pool"), E.arr(cfg, str(cfg.bc.val_split))
    Xt, Yt, Mt = tensors(tr)
    Xv, Yv, Mv = tensors(va)
    net = Predictor(Xt.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad, hist = float("inf"), None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(60):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 512):
            b = perm[i:i + 512]
            loss = masked_mse(net(Xt[b]), Yt[b], Mt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lv = float(masked_mse(net(Xv), Yv, Mv))
        hist.append(lv)
        if lv < best - 1e-5:
            best, best_state, bad = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(best_state)
    (out(cfg) / "train").mkdir(exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "d_in": int(Xt.shape[1]), "seed": seed, "val_mse": best,
                "epochs": len(hist)}, out(cfg) / "train" / f"predictor_seed{seed}.pt")
    print(f"seed {seed}: val MSE {best:.5f} after {len(hist)} epochs, {time.time() - t0:.0f} s", flush=True)


def load_pred(cfg, seed: int) -> Predictor:
    ck = torch.load(out(cfg) / "train" / f"predictor_seed{seed}.pt", map_location="cpu", weights_only=False)
    net = Predictor(ck["d_in"])
    net.load_state_dict(ck["state_dict"])
    return net.eval()


# ---- planner ----------------------------------------------------------------------------------------

def cost_tables(cfg) -> dict:
    """Per-depth action-cost statistics on the training pool (USD): ret[stat][d, k], ans[stat][d, t]."""
    tr = E.arr(cfg, "train_pool")
    D = tr.max_depth
    f = {"mean": np.mean, "q75": lambda x: np.quantile(x, .75), "q90": lambda x: np.quantile(x, .9),
         "q95": lambda x: np.quantile(x, .95)}
    res = {}
    for name, fn in f.items():
        ret = np.zeros((D, 2))
        ans = np.zeros((D + 1, T))
        for d in range(D + 1):
            nodes = np.flatnonzero(tr.depth == d)
            for t in range(T):
                ans[d, t] = fn(tr.ans_cost[:, nodes, t].ravel())
            if d < D:
                for k in range(2):
                    ret[d, k] = fn(tr.step[:, tr.child[nodes, k]].ravel())
        res[name] = (ret, ans)
    return res


def plan_costs(ret, ans, max_depth) -> np.ndarray:
    """c[d, s, t]: estimated cost of suffix s then tier t from a node at depth d (inf if too deep)."""
    c = np.full((max_depth + 1, NS, T), np.inf)
    for d in range(max_depth + 1):
        for j, s in enumerate(SUFFIXES):
            if d + len(s) > max_depth:
                continue
            r = sum(ret[d + i, k] for i, k in enumerate(s))
            c[d, j] = r + ans[d + len(s)]
    return c


FIRST = np.array([-1 if len(s) == 0 else s[0] for s in SUFFIXES])     # first RETRIEVE of each suffix


class Planner:
    """Policy for budgetrag.env.sim.rollout: bind(env) gives the episodes' question and node."""

    def __init__(self, preds: np.ndarray, costs: np.ndarray, delta: float):
        self.pred, self.costs, self.delta = preds, costs, delta     # pred (Q, N, NS, T)

    def bind(self, env):
        self.env = env

    def __call__(self, obs, mask, rng=None):
        e = self.env
        q, n = e.q, e.node
        d = e.a.depth[n]
        left = (e.b0 - e.spent)[:, None, None]
        v = self.pred[q, n]                                        # (B, NS, T)
        c = self.costs[d]                                          # (B, NS, T)
        v = np.where(c <= left, v - 1e-6 * c, -np.inf)
        ans_now = v[:, 0, :]                                       # (B, T)
        ret = np.stack([np.where((FIRST == k)[None, :, None], v, -np.inf).max(axis=(1, 2)) for k in range(2)], 1)
        score = np.concatenate([ret - self.delta, ans_now], 1)      # actions: R(3), R(5), A(S), A(M), A(L)
        score = np.where(mask, score, -np.inf)
        act = score.argmax(1)
        none = ~np.isfinite(score.max(1))
        act[none] = np.where(mask[none, 2], 2, mask[none].argmax(1))   # nothing fits: cheapest allowed answer
        return act


def predictions(cfg, a, seeds) -> np.ndarray:
    """Mean over the given seeds' predictors -> (Q, N, NS, T)."""
    X = torch.as_tensor(a.features[:, :, in_cols(a)].reshape(-1, len(in_cols(a))), dtype=torch.float32)
    with torch.no_grad():
        p = np.mean([load_pred(cfg, s)(X).numpy() for s in seeds], 0)
    return p.reshape(len(a.qids), len(a.paths), NS, T)


def run(a, mask, cr, pol, mult, q=None):
    q = np.arange(len(a.qids)) if q is None else q
    return rollout(a, mask, cr, pol, q, np.full(len(q), mult * cr))


def cmd_tune(cfg) -> None:
    t0 = time.time()
    view = str(cfg.env.view)
    mask, cr, mults = load_mask(cfg, view), E.c_ref_view(cfg, view), E.test_mults(cfg)
    va = E.arr(cfg, str(cfg.bc.val_split))
    ct = cost_tables(cfg)
    md = va.max_depth
    preds = {s: predictions(cfg, va, [s]) for s in SEEDS}
    grid = {}
    for st in STATS:
        costs = plan_costs(*ct[st], md)
        for dl in DELTAS:
            per_seed = []
            for s in SEEDS:
                f1 = [float(run(va, mask, cr, Planner(preds[s], costs, dl), m)["f1"].mean()) for m in mults]
                per_seed.append(auc(mults, f1))
            grid[f"{st}|{dl}"] = float(np.mean(per_seed))
            print(f"{st} delta {dl}: val AUC {grid[f'{st}|{dl}']:.4f}", flush=True)
    best = max(grid, key=grid.get)
    st, dl = best.split("|")
    # held-out check of the knob choice: choose on one half of validation, score on the other
    Q = len(va.qids)
    perm = np.random.default_rng(18).permutation(Q)
    folds = [np.sort(perm[: Q // 2]), np.sort(perm[Q // 2:])]
    cv = []
    for k in (0, 1):
        g = {}
        for key in grid:
            s_, d_ = key.split("|")
            costs = plan_costs(*ct[s_], md)
            g[key] = auc(mults, [float(run(va, mask, cr, Planner(preds[0], costs, float(d_)), m, folds[k])["f1"].mean())
                                 for m in mults])
        pick = max(g, key=g.get)
        s_, d_ = pick.split("|")
        costs = plan_costs(*ct[s_], md)
        other = folds[1 - k]
        cv.append({"picked": pick, "other_half_auc": auc(mults, [float(run(va, mask, cr, Planner(
            preds[0], costs, float(d_)), m, other)["f1"].mean()) for m in mults])})
    costs = plan_costs(*ct[st], md)
    seed_aucs = []
    for s in SEEDS:
        seed_aucs.append(auc(mults, [float(run(va, mask, cr, Planner(preds[s], costs, float(dl)), m)["f1"].mean())
                                     for m in mults]))
    res = {"grid": grid, "chosen": {"stat": st, "delta": float(dl)}, "val_auc_seeds": seed_aucs,
           "val_auc": float(np.mean(seed_aucs)), "cv": cv, "stage17_val_auc": S17_VAL,
           "decision": {"primary": bool(np.mean(seed_aucs) > S17_VAL)},
           "cost_tables": {k: {"ret": v[0].tolist(), "ans": v[1].tolist()} for k, v in ct.items()},
           "seconds": round(time.time() - t0, 1)}
    (out(cfg) / "tuning.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("chosen", "val_auc", "val_auc_seeds", "cv", "decision")}, indent=1))


# ---- freeze and test --------------------------------------------------------------------------------

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(cfg) -> dict:
    files = [ROOT / f for f in FROZEN_FILES]
    for d in FROZEN_DIRS:
        files += sorted(x for x in (ROOT / d).rglob("*") if x.is_file() and "__pycache__" not in x.parts)
    code = {str(f.relative_to(ROOT)).replace("\\", "/"): sha(f) for f in files}
    arts = {p.name: sha(p) for p in [out(cfg) / "train" / f"predictor_seed{s}.pt" for s in SEEDS]
            + [out(cfg) / "tuning.json"]}
    return {"code": code, "artefacts": arts}


def cmd_freeze(cfg) -> None:
    m = manifest(cfg)
    m["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out(cfg) / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"frozen: {len(m['code'])} code files, {len(m['artefacts'])} artefacts")


def cmd_test(cfg) -> None:
    mf = out(cfg) / "manifest.json"
    if not mf.exists():
        raise SystemExit("run freeze first")
    frozen, now = json.loads(mf.read_text(encoding="utf-8")), manifest(cfg)
    diff = [k for k in set(frozen["code"]) | set(now["code"]) if frozen["code"].get(k) != now["code"].get(k)]
    diff += [k for k in frozen["artefacts"] if frozen["artefacts"][k] != now["artefacts"].get(k)]
    if diff:
        raise SystemExit(f"changed since freeze: {sorted(diff)[:10]}")
    done = out(cfg) / "test_rows.parquet"
    if done.exists():
        raise SystemExit(f"{done} exists: the test sets are run once")
    view = str(cfg.env.view)
    mask, cr, mults = load_mask(cfg, view), E.c_ref_view(cfg, view), E.test_mults(cfg)
    tun = json.loads((out(cfg) / "tuning.json").read_text(encoding="utf-8"))
    st, dl = tun["chosen"]["stat"], float(tun["chosen"]["delta"])
    ct = tun["cost_tables"][st]
    rows = []
    for split in E.test_splits(cfg):
        a = E.arr(cfg, split, view)
        costs = plan_costs(np.array(ct["ret"]), np.array(ct["ans"]), a.max_depth)
        for s in SEEDS:
            p = predictions(cfg, a, [s])
            for m in mults:
                r = run(a, mask, cr, Planner(p, costs, dl), m)
                rows.append(pd.DataFrame({"run": f"seed{s}", "dataset": split[5:], "qid": a.qids, "budget": m,
                                          "f1": r["f1"], "cost": r["cost"] / cr, "over": r["over"],
                                          "searches": [len(x) - 1 for x in r["actions"]], "tier": r["tier"]}))
        print(f"{split} done", flush=True)
    rows = pd.concat(rows, ignore_index=True)
    rows.to_parquet(done)
    summarise(cfg, rows, mults, tun)


def summarise(cfg, rows, mults, tun) -> None:
    q = pd.read_parquet(repo_path(cfg.paths.reports) / "stage15" / "data" / "questions.parquet")
    q = q[q.view == "primary"]
    s17 = pd.read_parquet(repo_path(cfg.paths.reports) / "stage17" / "test_rows.parquet")
    s17 = s17[s17.run.str.startswith("seed")]
    sets = sorted(rows.dataset.unique())
    ref = {k: q[q.method == m] for k, m in COMPARE.items()}
    ref["Stage 17"] = s17
    res = {"mults": mults, "tuning": {k: tun[k] for k in ("chosen", "val_auc", "decision")}, "auc": {}, "vs": {}}
    seed_aucs = [np.mean([per_question(rows[(rows.run == f"seed{s}") & (rows.dataset == ds)], mults).mean()
                          for ds in sets]) for s in SEEDS]
    m_, h_ = seed_ci(seed_aucs)
    res["auc"]["stage18"] = {ds: float(per_question(rows[rows.dataset == ds], mults).mean()) for ds in sets}
    res["auc"]["stage18"].update({"mean": m_, "ci": h_, "per_seed": seed_aucs})
    for k, r in ref.items():
        res["auc"][k] = {ds: float(per_question(r[r.dataset == ds], mults).mean()) for ds in sets}
        res["auc"][k]["mean"] = float(np.mean([res["auc"][k][ds] for ds in sets]))
        tests = []
        for ds in sets:
            a = per_question(rows[rows.dataset == ds], mults)
            b = per_question(r[r.dataset == ds], mults).reindex(a.index)
            tests.append(paired_bootstrap(a.to_numpy(), b.to_numpy()))
        adj = holm([t["p"] for t in tests])
        res["vs"][k] = {ds: {"diff": t["diff"], "lo": t["lo"], "hi": t["hi"], "p_holm": float(p)}
                        for ds, t, p in zip(sets, tests, adj)}
    res["cost"] = {"mean_cost_cref": float(rows.cost.mean()), "over": float(rows.over.mean()),
                   "searches": float(rows.searches.mean()),
                   "f1_by_budget": rows.groupby("budget").f1.mean().round(4).to_dict(),
                   "tier_share": rows.tier.value_counts(normalize=True).sort_index().round(3).to_dict()}
    rp = repo_path(cfg.paths.reports) / "stage18"
    rp.mkdir(parents=True, exist_ok=True)
    (rp / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v["mean"] for k, v in res["auc"].items()}, indent=1))


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    opts = {k[2:]: v for k, v in (x.split("=", 1) for x in rest if x.startswith("--"))}
    cfg = load_config([x for x in rest if not x.startswith("--")])
    {"train": lambda: cmd_train(cfg, int(opts["seed"])), "tune": lambda: cmd_tune(cfg),
     "freeze": lambda: cmd_freeze(cfg), "test": lambda: cmd_test(cfg)}.get(cmd, lambda: sys.exit(__doc__))()


if __name__ == "__main__":
    main(sys.argv[1:])
