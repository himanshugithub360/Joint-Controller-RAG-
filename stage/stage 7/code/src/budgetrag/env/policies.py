# ====================================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: src/budgetrag/env/policies.py (reference copy; the code that runs is the original)
# Role in this stage: Seeded random policies over allowed actions (faithfulness gate, sanity baselines).
# ====================================================================================================

"""Seeded random policies over the allowed actions (faithfulness gate, sanity baselines).

RandomPolicy(p_answer=None) picks uniformly among the allowed actions. With p_answer set it first
chooses ANSWER with that probability (RETRIEVE otherwise, when both kinds are allowed), then a
uniform action of that kind. The gate uses three of them so that episodes cover shallow and deep
paths and every tier.
"""

from __future__ import annotations

import numpy as np


class RandomPolicy:
    def __init__(self, n_retrieve: int, p_answer: float | None = None, name: str = "uniform"):
        self.nK, self.p_answer, self.name = int(n_retrieve), p_answer, name

    def __call__(self, obs, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        m = np.asarray(mask, dtype=bool).copy()
        if self.p_answer is not None:
            can_r, can_a = m[:, :self.nK].any(1), m[:, self.nK:].any(1)
            pick_a = rng.random(len(m)) < self.p_answer
            both = can_r & can_a
            m[both & pick_a, :self.nK] = False
            m[both & ~pick_a, self.nK:] = False
        u = rng.random(m.shape) * m                       # uniform among the remaining allowed actions
        return np.argmax(u + m * 1e-12, axis=1)


def gate_policies(n_retrieve: int) -> list[RandomPolicy]:
    return [RandomPolicy(n_retrieve, None, "uniform"),
            RandomPolicy(n_retrieve, 0.7, "answer-leaning"),
            RandomPolicy(n_retrieve, 0.2, "retrieve-leaning")]


__all__ = ["RandomPolicy", "gate_policies"]
