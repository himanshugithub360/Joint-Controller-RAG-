# ====================================================================================================
# Stage 15: Statistics, figures and tables
# Source: src/budgetrag/eval/stats.py (reference copy; the code that runs is the original)
# Role in this stage: Seed confidence intervals, paired bootstrap over questions, Holm correction, per-question AUC weights.
# ====================================================================================================

"""Stage 15 statistics: seed confidence intervals, paired bootstrap over questions, Holm correction.

AUC is linear in the per-budget mean F1 (budgetrag.eval.curves.auc: trapezoid over log2 budget, divided
by the axis width), so it can be written per question as  AUC_q = sum_b w_b F1_{q,b}  with the
weights of auc_weights(). A question's AUC is therefore well defined, and a paired bootstrap that
resamples questions gives a confidence interval and a p-value for an AUC difference directly.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as st


def auc_weights(mults) -> np.ndarray:
    """w such that auc(mults, f1) == w @ f1 (mults in increasing order)."""
    x = np.log2(np.asarray(mults, dtype=np.float64))
    if np.any(np.diff(x) <= 0):
        raise ValueError("mults must be increasing")
    w = np.zeros(len(x))
    dx = np.diff(x)
    w[:-1] += dx / 2
    w[1:] += dx / 2
    return w / (x[-1] - x[0])


def seed_ci(values, level: float = 0.95) -> tuple[float, float]:
    """Mean and the half-width of a t confidence interval across seeds (0 for one value)."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float(v.mean()), 0.0
    h = st.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(h)


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean of a - b over questions, a percentile CI and a two-sided p-value from n resamples of the
    questions (the same resample for both, so the pairing is kept)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same shape")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bs = d[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [(1 - level) / 2, (1 + level) / 2])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(min(1.0, p)), "n": int(len(d))}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


__all__ = ["auc_weights", "seed_ci", "paired_bootstrap", "holm"]
