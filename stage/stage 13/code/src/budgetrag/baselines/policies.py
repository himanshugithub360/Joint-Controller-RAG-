# ====================================================================================================
# Stage 13: Baselines
# Source: src/budgetrag/baselines/policies.py (reference copy; the code that runs is the original)
# Role in this stage: B1-B8 as simulator policies (fixed plans, confidence stop) with the shared budget fallback.
# ====================================================================================================

"""Cache baselines as policies over the simulator (plan Stage 13, B1-B8).

Every policy here is called by budgetrag.env.sim.rollout exactly like the controller:
policy(obs, mask, rng) -> actions, with the same hard-budget action mask. The rule-based
baselines need to know which question and node each episode is at; rollout hands them the
environment through bind(env) before the first step (they read env.q, env.node, env.a).

Budget fallback (one rule for every rule-based baseline): when the action a baseline wants is
masked, it answers now, with its intended tier if that is allowed, else the largest allowed tier
below it, else any allowed answer, else any allowed action. So a baseline never takes a masked
action, exactly as the controller cannot.
"""

from __future__ import annotations

import numpy as np


def with_fallback(mask: np.ndarray, want: np.ndarray, tier: np.ndarray, nK: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    n, A = m.shape
    T = A - nK
    ar = np.arange(n)
    out = np.asarray(want, dtype=np.int64).copy()
    bad = ~m[ar, out]
    if not bad.any():
        return out
    ans = np.full(n, -1, dtype=np.int64)
    for t in range(T - 1, -1, -1):                   # the largest allowed tier at or below the intended one
        c = (t <= tier) & m[:, nK + t] & (ans < 0)
        ans[c] = nK + t
    rest = ans < 0
    if rest.any():
        any_ans = m[:, nK:].any(1)
        ans[rest & any_ans] = nK + np.argmax(m[rest & any_ans, nK:], 1)
        r2 = rest & ~any_ans
        ans[r2] = np.argmax(m[r2], 1)
    out[bad] = ans[bad]
    return out


class Bound:
    """A policy that reads the environment's state (question index, node) at each step."""

    env = None

    def bind(self, env) -> None:
        self.env = env


class PlanPolicy(Bound):
    """Retrieve with K_k until depth D, then answer with tier t; D, k, t per question (arrays over
    the questions of the split, indexed like CacheArrays.qids) or scalars. B1-B4, B6 and B8."""

    def __init__(self, depth, k, tier, n_questions: int, name: str = "plan"):
        self.depth = np.broadcast_to(np.asarray(depth, dtype=np.int64), (n_questions,))
        self.k = np.broadcast_to(np.asarray(k, dtype=np.int64), (n_questions,))
        self.tier = np.broadcast_to(np.asarray(tier, dtype=np.int64), (n_questions,))
        self.name = name

    def __call__(self, obs, mask, rng=None):
        e = self.env
        q, d = e.q, e.a.depth[e.node]
        nK = len(e.a.k_choices)
        want = np.where(d < self.depth[q], self.k[q], nK + self.tier[q])
        return with_fallback(mask, want, self.tier[q], nK)


class ConfidenceStop(Bound):
    """B5 (FLARE / AutoSearch style): answer with tier t as soon as the node's tentative answer is
    confident (mean token log-prob >= tau) or the tree ends, else RETRIEVE(K_k)."""

    def __init__(self, tau: float, k: int, tier: int, name: str = "confidence"):
        self.tau, self.k, self.tier, self.name = float(tau), int(k), int(tier), name

    def __call__(self, obs, mask, rng=None):
        e = self.env
        a = e.a
        nK = len(a.k_choices)
        d = a.depth[e.node]
        stop = (d >= e.max_depth) | (a.tent_logprob[e.q, e.node] >= self.tau)
        want = np.where(stop, nK + self.tier, self.k)
        return with_fallback(mask, want, np.full(len(want), self.tier), nK)


__all__ = ["with_fallback", "Bound", "PlanPolicy", "ConfidenceStop"]
