# ===============================================================================================
# Stage 13: Baselines
# Source: src/budgetrag/baselines/cascade.py (reference copy; the code that runs is the original)
# Role in this stage: B7: FrugalGPT-style cascade S -> M -> L at a fixed node.
# ===============================================================================================

"""B7: FrugalGPT-style cascade S -> M -> L at a fixed node.

The episode reaches the node like a PlanPolicy (same mask and fallback) and answers with S. Then,
while the last answer's mean token log-prob is below that tier's threshold and the next tier's
answer is affordable (its 95th-percentile mask estimate fits the budget left), the next tier is
also called, and its answer replaces the previous one. Every call is paid. The simulator's
episodes end at the first ANSWER, so the extra calls are added here from the same cache arrays and
prices: cost = reach(node) + the answer costs of every tier called.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from budgetrag.baselines.policies import PlanPolicy
from budgetrag.env.sim import rollout


def cascade_frame(a, mask, c_ref: float, lp: np.ndarray, depth: int, k: int, taus, mults) -> pd.DataFrame:
    """lp (Q, N, T) answer mean log-probs; taus: thresholds for S, M (len T - 1)."""
    Q = len(a.qids)
    T = len(a.tiers)
    mults = [float(m) for m in mults]
    q = np.tile(np.arange(Q), len(mults))
    b = np.repeat(np.asarray(mults) * c_ref, Q)
    pol = PlanPolicy(depth, k, 0, Q)
    r = rollout(a, mask, c_ref, pol, q, b)
    node, tier = r["node"].copy(), r["tier"].copy()
    cost = r["cost"].copy()
    d = a.depth[node]
    live = np.ones(len(q), dtype=bool)
    for t in range(1, T):
        prev = tier
        conf = lp[q, node, prev] >= taus[t - 1]
        afford = mask.ans[np.clip(d, 0, mask.max_depth), t] <= b - cost
        go = live & (prev == t - 1) & ~conf & afford
        cost = np.where(go, cost + a.ans_cost[q, node, t], cost)
        tier = np.where(go, t, tier)
        live = go
    return pd.DataFrame({"qid": a.qids[q], "mult": np.repeat(mults, Q), "f1": a.f1[q, node, tier].astype(float),
                         "em": a.em[q, node, tier].astype(float), "cost": cost / c_ref,
                         "over": cost > b * (1 + 1e-9), "depth": d, "tier": np.asarray(a.tiers)[tier],
                         "calls": tier + 1})


__all__ = ["cascade_frame"]
