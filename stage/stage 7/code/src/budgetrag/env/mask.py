# ======================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: src/budgetrag/env/mask.py (reference copy; the code that runs is the original)
# Role in this stage: Hard-budget action mask from 95th-percentile cost estimates.
# ======================================================================================

"""The hard-budget action mask (plan Stage 7, step 3; estimates from Stage 5, step 7).

With B_t the budget left at a node of depth d:
  RETRIEVE(K) is allowed iff d < max_depth and  c_ret(K, d) + c_ans(S, d + 1) <= B_t
  ANSWER(t)   is allowed iff                    c_ans(t, d)                   <= B_t
and if nothing is allowed, ANSWER(smallest tier) stays allowed. The c values are the 95th
percentiles of each action's cost over the training pool (mask_rows), so the mask is an estimate:
an episode can still overspend when its own call is dearer than the percentile. Stage 7 measures
how often (reports/STAGE_7_REPORT.md).

RETRIEVE's cost at step depth d is the child's step cost: the sub-query at the parent (none at
d = 0), one retrieval and the child's tentative answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

VIEWS = ("primary", "secondary", "gpu", "flops")


def mask_rows(cache: pd.DataFrame, quantile: float, views=VIEWS) -> list[dict]:
    """Percentile of each action's cost by step depth, every view (cache rows of one split)."""
    nodes = cache.drop_duplicates(["qid", "path"])
    nodes = nodes[nodes.depth > 0]
    nodes = nodes.assign(k=nodes.path.str.split("-").str[-1].astype(int))
    out = []
    for v in views:
        if f"step_{v}" not in cache.columns:
            continue
        for (dep, k), x in nodes.groupby(["depth", "k"]):
            out.append({"view": v, "action": f"RETRIEVE({k})", "depth": int(dep) - 1,
                        "q": float(x[f"step_{v}"].quantile(quantile)), "mean": float(x[f"step_{v}"].mean())})
        for (dep, t), x in cache.groupby(["depth", "tier"]):
            out.append({"view": v, "action": f"ANSWER({t})", "depth": int(dep),
                        "q": float(x[f"cost_{v}"].quantile(quantile)), "mean": float(x[f"cost_{v}"].mean())})
    return out


@dataclass
class MaskTable:
    ret: np.ndarray        # (max_depth, nK): estimate of RETRIEVE(K) taken at depth d
    ans: np.ndarray        # (max_depth + 1, T): estimate of ANSWER(t) at depth d
    k_choices: list[int]
    tiers: list[str]
    view: str
    source: str = ""

    @property
    def max_depth(self) -> int:
        return self.ret.shape[0]

    @classmethod
    def from_rows(cls, rows: list[dict], view: str, k_choices, tiers, max_depth: int, source: str = "",
                  stat: str = "q") -> "MaskTable":
        """Rows as written by mask_rows (with "view") or by Stage 5 (one view's list, no "view").
        A depth missing from the rows takes the largest estimate of that action at any depth."""
        rows = [r for r in rows if r.get("view", view) == view]
        def table(names, depths):
            out = np.full((len(depths), len(names)), np.nan)
            for j, a in enumerate(names):
                got = {int(r["depth"]): float(r[stat]) for r in rows if r["action"] == a}
                if not got:
                    raise ValueError(f"no mask estimate for {a} ({view})")
                for i, d in enumerate(depths):
                    out[i, j] = got.get(d, max(got.values()))
            return out
        ret = table([f"RETRIEVE({k})" for k in k_choices], range(max_depth))
        ans = table([f"ANSWER({t})" for t in tiers], range(max_depth + 1))
        return cls(ret=ret, ans=ans, k_choices=[int(k) for k in k_choices], tiers=list(tiers), view=view, source=source)

    def allowed(self, depth, b_left, max_depth: int | None = None) -> np.ndarray:
        """(..., nK + T) bool for nodes at `depth` with `b_left` budget left (broadcast together)."""
        md = self.max_depth if max_depth is None else min(int(max_depth), self.max_depth)
        depth = np.asarray(depth)
        b = np.asarray(b_left, dtype=np.float64)
        depth, b = np.broadcast_arrays(depth, b)
        d = np.clip(depth, 0, self.max_depth)
        dr = np.clip(depth, 0, self.max_depth - 1)
        need = self.ret[dr] + self.ans[np.clip(dr + 1, 0, self.max_depth), 0][..., None]
        ok_ret = (need <= b[..., None]) & (depth < md)[..., None]
        ok_ans = self.ans[d] <= b[..., None]
        m = np.concatenate([ok_ret, ok_ans], axis=-1)
        none = ~m.any(axis=-1)
        m[..., len(self.k_choices)] |= none
        return m

    def to_json(self) -> dict:
        return {"view": self.view, "source": self.source, "k_choices": self.k_choices, "tiers": self.tiers,
                "ret": self.ret.tolist(), "ans": self.ans.tolist()}


def load_mask(cfg, view: str = "primary", max_depth: int | None = None) -> MaskTable:
    """Stage 6's training-pool table if it exists, else Stage 5's provisional pilot table."""
    from budgetrag.config import repo_path
    rep = repo_path(cfg.paths.reports)
    md = int(cfg.cache.max_depth) if max_depth is None else int(max_depth)
    s6 = rep / "stage6" / "mask_costs.json"
    if s6.exists():
        rows, src = json.loads(s6.read_text(encoding="utf-8"))["table"], str(s6.relative_to(rep.parent))
    else:
        b5 = rep / "stage5" / "budgets.json"
        rows, src = json.loads(b5.read_text(encoding="utf-8"))[view]["mask"], str(b5.relative_to(rep.parent)) + " (pilot)"
    return MaskTable.from_rows(rows, view, cfg.retrieval.K_choices, list(cfg.models.tiers), md, source=src)


__all__ = ["mask_rows", "MaskTable", "load_mask", "VIEWS"]
