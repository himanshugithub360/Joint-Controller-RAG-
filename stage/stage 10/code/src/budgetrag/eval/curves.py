# ====================================================================================================
# Stage 10: Behaviour cloning
# Source: src/budgetrag/eval/curves.py (reference copy; the code that runs is the original)
# Role in this stage: F1-cost curves, their AUC, and the fixed-strategy baselines B1-B3 from the cache.
# ====================================================================================================

"""F1-cost curves and their AUC, and the fixed-strategy baselines B1-B3 read from the cache.

AUC (the plan names "AUC of the F1-cost curve" without fixing the axis; this is the definition
used from Stage 10 on): the curve is F1 against the budget B_0 at the test budgets
(0.5 ... 12 x c_ref), the x axis is log2(B_0 / c_ref), and the area (trapezoid rule) is divided by
the width of the axis. So AUC is a budget-weighted mean F1 on the same 0-1 scale as F1, and every
method is compared on the same x values. (The realised mean cost of each point is reported next
to it; it is not the x axis, because different methods would then cover different cost ranges.)

Fixed strategies (plan Stage 13, B1-B3): always take the same path and answer with the same tier:
  B1 no retrieval        the root, each tier
  B2 single-step         RETRIEVE(K) once, each K and tier
  B3 fixed 3-step        RETRIEVE(K) three times with the same K, each K and tier
Under a hard budget an episode whose path costs more than B_0 scores F1 = 0 (as in the Stage 7
report's "best fixed" column); Stage 13 runs them as full baselines.
"""

from __future__ import annotations

import numpy as np


def auc(mults, f1) -> float:
    """Normalised area under F1 vs log2(budget multiple) (trapezoid)."""
    x = np.log2(np.asarray(mults, dtype=np.float64))
    y = np.asarray(f1, dtype=np.float64)
    if len(x) < 2:
        return float(y.mean())
    o = np.argsort(x)
    x, y = x[o], y[o]
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0]))


def fixed_strategies(a, max_depth: int | None = None) -> list[tuple[str, str, int, int]]:
    """(baseline id, name, node, tier) for B1-B3 over the cache arrays `a`."""
    md = a.max_depth if max_depth is None else max_depth
    idx = {p: i for i, p in enumerate(a.paths)}
    out = []
    for t, tier in enumerate(a.tiers):
        out.append(("B1", f"no retrieval {tier}", idx[""], t))
    for k in a.k_choices:
        for t, tier in enumerate(a.tiers):
            out.append(("B2", f"1-step K={k} {tier}", idx[str(k)], t))
    if md >= 3:
        for k in a.k_choices:
            for t, tier in enumerate(a.tiers):
                out.append(("B3", f"3-step K={k} {tier}", idx["-".join([str(k)] * 3)], t))
    return out


def fixed_curves(a, c_ref: float, mults) -> list[dict]:
    """F1 (0 when over budget), mean cost and AUC of every B1-B3 strategy at the given budgets."""
    total = a.reach[:, :, None] + a.ans_cost
    rows = []
    for bid, name, n, t in fixed_strategies(a):
        f1 = [float((a.f1[:, n, t] * (total[:, n, t] <= m * c_ref * (1 + 1e-9))).mean()) for m in mults]
        rows.append({"id": bid, "name": name, "f1": f1, "cost": float(total[:, n, t].mean() / c_ref),
                     "auc": auc(mults, f1)})
    return rows


__all__ = ["auc", "fixed_strategies", "fixed_curves"]
