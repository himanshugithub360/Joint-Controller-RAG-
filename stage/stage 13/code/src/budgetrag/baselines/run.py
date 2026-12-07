# ====================================================================================================
# Stage 13: Baselines
# Source: src/budgetrag/baselines/run.py (reference copy; the code that runs is the original)
# Role in this stage: Runs a method on a split and returns rows in the common output format; per-budget knob choice.
# ====================================================================================================

"""Running a method on a split, and the common output format (plan Stage 13, done-when).

Every method, ours included, gives one row per (question, test budget): qid, mult (B_0 / c_ref),
f1, em, cost (in c_ref), over (real cost above B_0), depth and tier of the answer. curve() turns
those rows into the result row of a method: F1, EM, mean cost and over-budget share at each
test budget, and the AUC (budgetrag.eval.curves).

Baselines with a knob (a threshold, K, a tier) get it chosen separately at each test budget on
the training pool, then run once on the evaluation split (select_per_budget).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from budgetrag.env.sim import rollout
from budgetrag.eval.curves import auc

Runner = Callable[[object, list], pd.DataFrame]      # (arrays, mults) -> per-episode rows


def episodes(a, mask, c_ref: float, policy, mults, seed: int = 0) -> pd.DataFrame:
    Q = len(a.qids)
    mults = [float(m) for m in mults]
    q = np.tile(np.arange(Q), len(mults))
    b = np.repeat(np.asarray(mults) * c_ref, Q)
    r = rollout(a, mask, c_ref, policy, q, b, seed=seed)
    n, t = r["node"], r["tier"]
    return pd.DataFrame({"qid": a.qids[q], "mult": np.repeat(mults, Q), "f1": r["f1"], "em": a.em[q, n, t].astype(float),
                         "cost": r["cost"] / c_ref, "over": r["over"], "depth": a.depth[n],
                         "tier": np.asarray(a.tiers)[t]})


def curve(df: pd.DataFrame) -> dict:
    g = df.groupby("mult")
    ms = [float(m) for m in g.f1.mean().index]
    f1 = g.f1.mean().tolist()
    return {"mults": ms, "f1": f1, "em": g.em.mean().tolist(), "cost": g.cost.mean().tolist(),
            "over": g.over.mean().tolist(), "depth": g.depth.mean().tolist(), "auc": auc(ms, f1)}


def select_per_budget(configs: dict[str, Runner], train, val, mults, log=print) -> tuple[pd.DataFrame, dict]:
    """For each test budget, the config with the best training-pool F1 (ties: the cheaper), run on val."""
    score = {}
    for name, run in configs.items():
        df = run(train, mults)
        g = df.groupby("mult")
        score[name] = (g.f1.mean(), g.cost.mean())
    parts, choice = [], {}
    for m in mults:
        best = max(score, key=lambda k: (round(score[k][0][float(m)], 9), -score[k][1][float(m)]))
        choice[float(m)] = {"config": best, "train_f1": float(score[best][0][float(m)])}
        parts.append(configs[best](val, [m]))
    out = pd.concat(parts, ignore_index=True)
    log("  chosen per budget: " + ", ".join(f"{m:g}: {c['config']}" for m, c in choice.items()))
    return out, choice


__all__ = ["episodes", "curve", "select_per_budget"]
