# ================================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: src/budgetrag/env/arrays.py (reference copy; the code that runs is the original)
# Role in this stage: Loads one split's cache into dense arrays indexed by (question, node, tier).
# ================================================================================================

"""The outcome cache of one split as dense arrays (plan Stage 7, step 1).

Nodes are numbered in budgetrag.cache.tree.paths order (root, depth 1, depth 2, depth 3), so a
lower node index never has a greater depth. child[n, k] is the node reached by RETRIEVE(K_k)
from n (-1 at the deepest level); parent[n] is -1 for the root.

Costs (one price view, USD):
  step[q, n]      cost of arriving at n from its parent (sub-query, retrieval, tentative answer);
                  the root's is its tentative answer, which every episode pays before deciding
  reach[q, n]     cumulative step costs root .. n (what an episode has paid on arrival at n)
  ans_cost[q,n,t] the tier-t answer at n
An episode that answers with tier t at node n costs reach[q, n] + ans_cost[q, n, t].

A partial cache (fewer depths than the full tree) is allowed: max_depth is then the deepest level
every question has, and deeper nodes are left out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from budgetrag.cache import tree

COLS = ["qid", "path", "depth", "tier", "f1", "em", "answer", "scores", "tentative_logprob"]


def action_names(k_choices, tiers) -> list[str]:
    return [f"RETRIEVE({k})" for k in k_choices] + [f"ANSWER({t})" for t in tiers]


@dataclass
class CacheArrays:
    qids: np.ndarray                 # (Q,)
    paths: list[str]                 # (N,)
    depth: np.ndarray                # (N,) int
    child: np.ndarray                # (N, nK) int, -1 = none
    parent: np.ndarray               # (N,) int, -1 = root
    via: np.ndarray                  # (N,) index of the RETRIEVE action that reaches n (-1 root)
    k_choices: list[int]
    tiers: list[str]
    view: str
    f1: np.ndarray                   # (Q, N, T) float32
    em: np.ndarray                   # (Q, N, T) float32
    ans_cost: np.ndarray             # (Q, N, T) float64
    step: np.ndarray                 # (Q, N) float64
    reach: np.ndarray                # (Q, N) float64
    tent_logprob: np.ndarray         # (Q, N) float32
    score_mean: np.ndarray           # (Q, N) float32, mean retrieval score of the node's passages (root 0)
    max_depth: int
    answers: np.ndarray | None = None          # (Q, N, T) object, extracted answers (kept for the gate)
    features: np.ndarray | None = None         # (Q, N, F) float32, filled by Stage 8
    meta: dict = field(default_factory=dict)

    @property
    def n_actions(self) -> int:
        return len(self.k_choices) + len(self.tiers)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.f1.shape

    def subset(self, qidx) -> "CacheArrays":
        qidx = np.asarray(qidx)
        sub = {k: getattr(self, k)[qidx] for k in ("qids", "f1", "em", "ans_cost", "step", "reach", "tent_logprob",
                                                   "score_mean")}
        for k in ("answers", "features"):
            v = getattr(self, k)
            sub[k] = None if v is None else v[qidx]
        rest = {k: getattr(self, k) for k in ("paths", "depth", "child", "parent", "via", "k_choices", "tiers", "view",
                                               "max_depth", "meta")}
        return CacheArrays(**rest, **sub)

    def path_actions(self, n: int) -> list[int]:
        """RETRIEVE actions from the root to node n."""
        out = []
        while self.parent[n] >= 0:
            out.append(int(self.via[n]))
            n = int(self.parent[n])
        return out[::-1]


def node_table(k_choices, max_depth: int):
    paths = tree.paths(k_choices, max_depth)
    idx = {p: i for i, p in enumerate(paths)}
    depth = np.array([tree.depth(p) for p in paths])
    child = np.full((len(paths), len(k_choices)), -1)
    parent = np.full(len(paths), -1)
    via = np.full(len(paths), -1)
    for i, p in enumerate(paths):
        if depth[i] < max_depth:
            for j, k in enumerate(k_choices):
                c = idx[tree.child_path(p, k)]
                child[i, j], parent[c], via[c] = c, i, j
    return paths, idx, depth, child, parent, via


def from_frame(df: pd.DataFrame, view: str, k_choices, tiers, max_depth: int | None = None,
               keep_answers: bool = False) -> CacheArrays:
    """Cache rows (one per question, node, tier) -> arrays. max_depth None = deepest complete level."""
    k_choices, tiers = [int(k) for k in k_choices], list(tiers)
    if max_depth is None:
        per = df.groupby("depth").qid.nunique()
        nq = df.qid.nunique()
        full = [int(d) for d, n in per.items() if n == nq]
        max_depth = max(d for d in range(len(full)) if all(x in full for x in range(d + 1)))
    df = df[df.depth <= max_depth]
    paths, idx, depth, child, parent, via = node_table(k_choices, max_depth)
    qids = np.array(sorted(df.qid.unique()), dtype=object)
    qi = pd.Index(qids).get_indexer(df.qid)
    ni = df.path.map(idx).to_numpy()
    ti = pd.Index(tiers).get_indexer(df.tier)
    if (ti < 0).any() or np.isnan(ni.astype(float)).any():
        raise ValueError("cache rows with unknown tiers or paths")
    ni = ni.astype(int)
    Q, N, T = len(qids), len(paths), len(tiers)
    want = Q * N * T
    if len(df) != want or len(set(zip(qi, ni, ti))) != want:
        raise ValueError(f"cache is not complete to depth {max_depth}: {len(df)} rows, want {want}")

    def cube(col, dtype):
        a = np.zeros((Q, N, T), dtype=dtype)
        a[qi, ni, ti] = df[col].to_numpy()
        return a

    first = df.tier.to_numpy() == tiers[0]
    def plane(col, dtype):
        a = np.zeros((Q, N), dtype=dtype)
        a[qi[first], ni[first]] = df[col].to_numpy()[first]
        return a

    sm = np.zeros((Q, N), dtype=np.float32)
    sm[qi[first], ni[first]] = [float(np.mean(s)) if len(s) else 0.0 for s in df.scores.to_numpy()[first]]
    answers = None
    if keep_answers:
        answers = np.empty((Q, N, T), dtype=object)
        answers[qi, ni, ti] = df.answer.to_numpy()
    tl = plane("tentative_logprob", np.float32)
    feats = None
    if "features" in df.columns:
        fr = np.stack(df.features.to_numpy()[first]).astype(np.float32)
        feats = np.zeros((Q, N, fr.shape[1]), dtype=np.float32)
        feats[qi[first], ni[first]] = fr
    return CacheArrays(features=feats, qids=qids, paths=paths, depth=depth, child=child, parent=parent, via=via,
                       k_choices=k_choices, tiers=tiers, view=view,
                       f1=cube("f1", np.float32), em=cube("em", np.float32), ans_cost=cube(f"cost_{view}", np.float64),
                       step=plane(f"step_{view}", np.float64), reach=plane(f"reach_{view}", np.float64),
                       tent_logprob=np.nan_to_num(tl), score_mean=sm, max_depth=int(max_depth), answers=answers)


def read_split(cache_dir: Path, split: str, view: str, features: bool = False) -> pd.DataFrame:
    files = sorted((cache_dir / split).glob("shard_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no cache shards under {cache_dir / split}: run scripts/s06_cache.py build")
    cols = COLS + [f"cost_{view}", f"step_{view}", f"reach_{view}"] + (["features"] if features else [])
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def load_split(cfg, split: str, view: str = "primary", keep_answers: bool = False,
               frame: pd.DataFrame | None = None, features: bool = False) -> CacheArrays:
    """features=True: add the Stage 8 node features (cache column "features"), standardised with
    the train-pool scaler, so the simulator's observation is the 84-dimensional one."""
    from budgetrag.config import repo_path
    df = frame if frame is not None else read_split(repo_path(cfg.cache.out), split, view, features)
    if "split" in df.columns:
        df = df[df.split == split]
    if not features and "features" in df.columns:
        df = df.drop(columns="features")
    a = from_frame(df, view, cfg.retrieval.K_choices, list(cfg.models.tiers), keep_answers=keep_answers)
    if features:
        from budgetrag.features import Scaler
        sc = Scaler.load(repo_path(cfg.features.out) / "scaler.json")
        a.features = sc.transform(a.features)
        a.meta["feature_names"] = sc.names
    a.meta["split"] = split
    return a


__all__ = ["CacheArrays", "action_names", "node_table", "from_frame", "read_split", "load_split"]
