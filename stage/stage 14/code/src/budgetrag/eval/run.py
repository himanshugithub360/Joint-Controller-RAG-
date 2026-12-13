# ====================================================================================================
# Stage 14: Evaluation runs and experiments
# Source: src/budgetrag/eval/run.py (reference copy; the code that runs is the original)
# Role in this stage: Per-question rows in the plan's format: tokens, calls and estimated latency from the logged calls.
# ====================================================================================================

"""Stage 14 evaluation runner: one row per (method, seed, dataset, question, budget).

Row format (plan Stage 14): method, seed, dataset, qid, budget, answer, em, f1, depth, tier, cost,
n_in, n_out, calls, latency_ms, violated; plus split, id (baseline id), family, f1_hard (F1 with an
over-budget answer scored 0), searches and path (the
cached node answered at, "" = root).

Every method except the RL agents is a policy run by the simulator over the test cache
(budgetrag.env.sim.rollout). The faithfulness gate (Stage 7) showed the cache replays live runs
(99.2% identical answers, 0.02% cost difference), so an episode's answer, F1 and cost are those of
the live run it stands for. Tokens, calls and latency are read from the logged calls of the cached
path (PathStats):

  calls       the helper's tentative answer at every node of the path (the root's included), its
              sub-query at every node it retrieves from below the root (the root searches the
              question), and the final answer
  n_in/n_out  the tokens of those calls
  latency_ms  logged generation time of those calls (vLLM batch time shared out per call; the 7B
              tier runs on two GPUs at once, so its wall time is half its GPU-seconds) plus 0.254 s
              per E5 search (Stage 2's amortised time). This is a throughput-based estimate on the
              fixed Kaggle T4 allocation, not a measured single-request latency.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from budgetrag.env.sim import rollout

ROW_COLS = ["method", "id", "family", "seed", "split", "dataset", "qid", "budget", "answer", "em", "f1", "f1_hard",
            "depth", "searches", "path", "tier", "cost", "n_in", "n_out", "calls", "latency_ms", "violated"]


@dataclass
class PathStats:
    """Per (question, node): totals of the helper calls on the path root .. node; per (question, node,
    tier): the answer call."""
    h_in: np.ndarray        # (Q, N)
    h_out: np.ndarray
    h_wall: np.ndarray      # seconds
    h_calls: np.ndarray
    a_in: np.ndarray        # (Q, N, T)
    a_out: np.ndarray
    a_wall: np.ndarray


def path_stats(cfg, a, cache_frame: pd.DataFrame) -> PathStats:
    """cache_frame: the split's cache rows with n_in, n_out, gpu_s (one per question, node, tier)."""
    from budgetrag.config import repo_path
    Q, N, T = a.shape
    tp = {str(m): int(cfg.models.tensor_parallel[t]) for t, m in cfg.models.tiers.items()}
    qi = pd.Index(a.qids).get_indexer(cache_frame.qid)
    ni = pd.Index(a.paths).get_indexer(cache_frame.path)
    ti = pd.Index(a.tiers).get_indexer(cache_frame.tier)
    ok = (qi >= 0) & (ni >= 0) & (ti >= 0)
    a_in, a_out, a_wall = (np.zeros((Q, N, T)) for _ in range(3))
    div = cache_frame.model.map(lambda m: tp.get(str(m), 1)).to_numpy()
    a_in[qi[ok], ni[ok], ti[ok]] = cache_frame.n_in.to_numpy()[ok]
    a_out[qi[ok], ni[ok], ti[ok]] = cache_frame.n_out.to_numpy()[ok]
    a_wall[qi[ok], ni[ok], ti[ok]] = (cache_frame.gpu_s.to_numpy() / div)[ok]

    work = repo_path(cfg.cache.work)
    nodes = pd.read_parquet(work / "nodes.parquet", columns=["qid", "path", "key_tentative", "key_subquery"])
    nodes = nodes[nodes.qid.isin(set(a.qids))]
    con = sqlite3.connect(work / "gens.sqlite")
    keys = set(nodes.key_tentative.dropna()) | set(nodes.key_subquery.dropna())
    g = pd.read_sql("select key, n_in, n_out, gpu_s from gens", con).set_index("key")
    con.close()
    g = g[g.index.isin(keys)]
    nq = pd.Index(a.qids).get_indexer(nodes.qid)
    nn_ = pd.Index(a.paths).get_indexer(nodes.path)
    keep = (nq >= 0) & (nn_ >= 0)
    t_in, t_out, t_s = (np.zeros((Q, N)) for _ in range(3))
    s_in, s_out, s_s, s_has = (np.zeros((Q, N)) for _ in range(4))
    for col, (x_in, x_out, x_s) in (("key_tentative", (t_in, t_out, t_s)), ("key_subquery", (s_in, s_out, s_s))):
        r = g.reindex(nodes[col].to_numpy())
        has = r.n_in.notna().to_numpy() & keep
        x_in[nq[has], nn_[has]] = r.n_in.to_numpy()[has]
        x_out[nq[has], nn_[has]] = r.n_out.to_numpy()[has]
        x_s[nq[has], nn_[has]] = r.gpu_s.to_numpy()[has]
        if col == "key_subquery":
            s_has[nq[has], nn_[has]] = 1.0
    # cumulative along the path: own tentative answer + parent's sub-query (only below the root's children)
    h_in, h_out, h_s, h_c = (np.zeros((Q, N)) for _ in range(4))
    for n in range(N):                                   # parents have smaller indices
        p = a.parent[n]
        h_in[:, n], h_out[:, n], h_s[:, n], h_c[:, n] = t_in[:, n], t_out[:, n], t_s[:, n], 1.0
        if p >= 0:
            sub = a.depth[p] >= 1                         # the root searches the question itself
            h_in[:, n] += h_in[:, p] + (s_in[:, p] if sub else 0)
            h_out[:, n] += h_out[:, p] + (s_out[:, p] if sub else 0)
            h_s[:, n] += h_s[:, p] + (s_s[:, p] if sub else 0)
            h_c[:, n] += h_c[:, p] + (s_has[:, p] if sub else 0)
    return PathStats(h_in=h_in, h_out=h_out, h_wall=h_s, h_calls=h_c, a_in=a_in, a_out=a_out, a_wall=a_wall)


def rows_from_rollout(a, st: PathStats, r: dict, c_ref: float, *, method: str, mid: str, family: str, seed: int,
                      dataset: pd.Series, retrieval_s: float) -> pd.DataFrame:
    """rollout() results -> plan rows. dataset: qid -> dataset name."""
    q, n, t = r["qidx"], r["node"], r["tier"]
    if (t < 0).any():
        raise ValueError("unfinished episodes")
    over = r["over"].astype(bool)
    d = a.depth[n]
    f1 = r["f1"].astype(float)
    ans = a.answers[q, n, t] if a.answers is not None else np.full(len(q), None, dtype=object)
    qids = a.qids[q]
    return pd.DataFrame({
        "method": method, "id": mid, "family": family, "seed": int(seed), "split": a.meta.get("split"),
        "dataset": dataset.reindex(qids).to_numpy(), "qid": qids, "budget": np.round(r["budget"] / c_ref, 6), "answer": ans,
        "em": a.em[q, n, t].astype(float), "f1": f1, "f1_hard": np.where(over, 0.0, f1), "depth": d, "searches": d,
        "path": np.asarray(a.paths, dtype=object)[n],
        "tier": np.asarray(a.tiers)[t], "cost": r["cost"] / c_ref,
        "n_in": (st.h_in[q, n] + st.a_in[q, n, t]).astype(np.int64),
        "n_out": (st.h_out[q, n] + st.a_out[q, n, t]).astype(np.int64),
        "calls": (st.h_calls[q, n] + 1).astype(np.int64),
        "latency_ms": 1000.0 * (st.h_wall[q, n] + st.a_wall[q, n, t] + retrieval_s * d),
        "violated": over})[ROW_COLS]


def run_policy(a, mask, c_ref: float, policy, mults, st: PathStats, dataset: pd.Series, retrieval_s: float,
               *, method: str, mid: str, family: str, seed: int = 0, rollout_seed: int = 0) -> pd.DataFrame:
    Q = len(a.qids)
    mults = [float(m) for m in mults]
    qidx = np.tile(np.arange(Q), len(mults))
    b = np.repeat(np.asarray(mults) * c_ref, Q)
    r = rollout(a, mask, c_ref, policy, qidx, b, seed=rollout_seed)
    return rows_from_rollout(a, st, r, c_ref, method=method, mid=mid, family=family, seed=seed, dataset=dataset,
                             retrieval_s=retrieval_s)


def oracle_rows(a, c_ref: float, mults, st: PathStats, dataset: pd.Series, retrieval_s: float) -> pd.DataFrame:
    from budgetrag.env.oracle import oracle
    parts = []
    Q = len(a.qids)
    for m in mults:
        o = oracle(a, float(m) * c_ref)
        r = {"qidx": np.arange(Q), "node": o["node"], "tier": o["tier"], "f1": o["f1"], "cost": o["cost"],
             "over": o["over"], "budget": np.full(Q, float(m) * c_ref)}
        parts.append(rows_from_rollout(a, st, r, c_ref, method="Oracle", mid="oracle", family="oracle", seed=0,
                                       dataset=dataset, retrieval_s=retrieval_s))
    return pd.concat(parts, ignore_index=True)


def write_rows(df: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, compression="gzip")


__all__ = ["ROW_COLS", "PathStats", "path_stats", "rows_from_rollout", "run_policy", "oracle_rows", "write_rows"]
