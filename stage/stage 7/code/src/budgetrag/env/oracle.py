# ================================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: src/budgetrag/env/oracle.py (reference copy; the code that runs is the original)
# Role in this stage: Oracle: best F1 over every within-budget path and tier, cheapest among ties.
# ================================================================================================

"""The oracle (plan Stage 7, step 5): for each (question, B_0) the best F1 over every path and
answer tier (at most 15 x 3 = 45) whose total cost is within B_0, the cheapest among ties.

  k*(q, B_0) = argmin { c_q(k) : c_q(k) <= B_0, F1_q(k) = max_{k': c_q(k') <= B_0} F1_q(k') }

Two versions:
  respect_mask=False  the plan's definition (any within-budget path): the upper bound reported
                      next to every method.
  respect_mask=True   also every action on the path must be allowed by the action mask at the
                      budget left there. These are the behaviour-cloning labels (Stage 10): a
                      masked policy can only imitate actions it is allowed to take.
Remaining ties (equal F1 and cost) go to the shallower node, then the smaller tier.
If no path fits (B_0 below the cheapest path), the result is the cheapest allowed path and
`over` is set; with respect_mask=False that is the cheapest path overall.
"""

from __future__ import annotations

import numpy as np

from budgetrag.env.arrays import CacheArrays
from budgetrag.env.mask import MaskTable

TOL = 1e-9


def path_feasible(a: CacheArrays, mask: MaskTable, b0: np.ndarray) -> np.ndarray:
    """(Q, N, T) bool: the mask allows every RETRIEVE on the way to node n and ANSWER(t) at n."""
    md = min(a.max_depth, mask.max_depth)
    left = b0[:, None] - a.reach                                       # (Q, N) budget left on arrival
    allow = mask.allowed(a.depth[None, :], left, md)                   # (Q, N, A)
    nK = len(a.k_choices)
    ok = np.ones(left.shape, dtype=bool)
    for n in range(len(a.paths)):                                      # parents come first
        p = a.parent[n]
        if p >= 0:
            ok[:, n] = ok[:, p] & allow[:, p, a.via[n]]
    ok &= a.depth[None, :] <= md
    return ok[:, :, None] & allow[:, :, nK:]


def oracle(a: CacheArrays, b0, mask: MaskTable | None = None, respect_mask: bool = False) -> dict:
    """b0: (Q,) budgets in USD for the questions of `a` (or a scalar for all)."""
    Q, N, T = a.shape
    b0 = np.broadcast_to(np.asarray(b0, dtype=np.float64), (Q,)).copy()
    total = a.reach[:, :, None] + a.ans_cost                            # (Q, N, T)
    valid = np.broadcast_to((np.arange(N) >= 0)[None, :, None], total.shape).copy()
    if respect_mask:
        if mask is None:
            raise ValueError("respect_mask needs the mask table")
        valid &= path_feasible(a, mask, b0)
    within = valid & (total <= b0[:, None, None] * (1 + TOL))
    over = ~within.reshape(Q, -1).any(1)
    cand = np.where(over[:, None, None], valid, within)
    f1 = np.where(cand, a.f1, -np.inf)
    best = f1.reshape(Q, -1).max(1)
    tie = cand & (a.f1 >= best[:, None, None] - TOL)
    # over-budget fallback: cheapest allowed path, whatever its F1
    tie = np.where(over[:, None, None], cand, tie)
    c = np.where(tie, total, np.inf).reshape(Q, -1)
    cmin = c.min(1)
    # nodes are in depth order and tiers small-first, so the first minimum is the shallowest/smallest
    k = np.argmax(c <= cmin[:, None] * (1 + TOL) + 1e-15, axis=1)
    node, tier = np.divmod(k, T)
    qi = np.arange(Q)
    nK = len(a.k_choices)
    actions = [a.path_actions(int(n)) + [nK + int(t)] for n, t in zip(node, tier)]
    return {"node": node, "tier": tier, "f1": a.f1[qi, node, tier].astype(np.float64), "em": a.em[qi, node, tier],
            "cost": total[qi, node, tier], "budget": b0, "over": over, "actions": actions}


__all__ = ["oracle", "path_feasible"]
