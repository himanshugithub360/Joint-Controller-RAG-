# ====================================================================================================
# Stage 13: Baselines
# Source: src/budgetrag/baselines/restrict.py (reference copy; the code that runs is the original)
# Role in this stage: B9 / B10: our method with the tier or the depth fixed (a restricted action mask).
# ====================================================================================================

"""B9 / B10: our method with one decision taken away (plan: "config flags").

RestrictedMask wraps the hard-budget MaskTable and removes actions, so the oracle labels
(oracle(respect_mask=True), controller.bc.optimal_sets), behaviour cloning and the simulator all
see the smaller action set through the one object they already take:

  tier=t          B9, tier fixed: ANSWER(t) is the only answer; the controller still chooses when
                  to stop and which K to retrieve. If nothing is left allowed, ANSWER(t) is
                  forced (the episode may then overspend, as the base mask's ANSWER(S) fallback).
  depth=D, k=j    B10, depth fixed: RETRIEVE(K_j) until depth D (answering earlier only when that
                  retrieval is not affordable), then answer; the controller only picks the tier.
"""

from __future__ import annotations

import numpy as np

from budgetrag.env.mask import MaskTable


class RestrictedMask:
    def __init__(self, base: MaskTable, tier: int | None = None, depth: int | None = None, k: int | None = None):
        if (tier is None) == (depth is None):
            raise ValueError("give either tier (B9) or depth and k (B10)")
        if depth is not None and k is None:
            raise ValueError("depth needs k")
        self.base, self.tier, self.depth, self.k = base, tier, depth, k

    def __getattr__(self, name):          # ret, ans, k_choices, tiers, view, source, max_depth, to_json
        return getattr(self.base, name)

    @property
    def max_depth(self) -> int:
        return self.base.max_depth

    def describe(self) -> str:
        if self.tier is not None:
            return f"tier fixed to {self.base.tiers[self.tier]}"
        return f"depth fixed to {self.depth} with K = {self.base.k_choices[self.k]}"

    def allowed(self, depth, b_left, max_depth: int | None = None) -> np.ndarray:
        m = self.base.allowed(depth, b_left, max_depth)
        nK = len(self.base.k_choices)
        if self.tier is not None:
            t = nK + self.tier
            keep = m[..., t].copy()
            m[..., nK:] = False
            m[..., t] = keep
            m[..., t] |= ~m.any(axis=-1)
            return m
        d = np.broadcast_to(np.asarray(depth), m.shape[:-1])
        r = m[..., self.k] & (d < self.depth)
        m[..., :nK] = False
        m[..., self.k] = r
        m[..., nK:] &= ~r[..., None]
        m[..., nK] |= ~m.any(axis=-1)
        return m


__all__ = ["RestrictedMask"]
