# ========================================================================================
# Stage 5: Cost model, price table and budgets
# Source: src/budgetrag/cost/model.py (reference copy; the code that runs is the original)
# Role in this stage: Cost of one call, one step and one path; c_ref and the budget grid.
# ========================================================================================

"""The cost of a call, a step and a path (plan Stage 5, steps 2-5).

One LLM call on model M with n_in input and n_out output tokens costs (linear token-price
form, as in FrugalGPT):

    c = p_in(M) * n_in + p_out(M) * n_out          (p in USD per token)

A RETRIEVE step pays for the sub-query (helper; none when the root searches the question
itself), one retrieval and the tentative answer at the new node (helper). An ANSWER step
pays for one tier call. The root's tentative answer is paid once, at the start of every
episode (it is part of the first observation).

Two other views come from the same logs:
    gpu    GPU-seconds x a stated GPU-hour rate (retrieval: its measured seconds x that rate)
    flops  2 x parameters x (n_in + n_out)          (retrieval: 0, reported separately)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .prices import PriceTable

VIEWS = ("primary", "secondary", "gpu", "flops")


def call_cost(table: PriceTable, model: str, n_in, n_out):
    """USD for one call (or arrays of calls of the same model)."""
    p_in, p_out = table.rate(model)
    return (p_in * np.asarray(n_in, dtype=float) + p_out * np.asarray(n_out, dtype=float)) / 1e6


def token_costs(table: PriceTable, calls: pd.DataFrame) -> pd.Series:
    """USD per row of a frame with columns model, n_in, n_out (any mix of models)."""
    out = pd.Series(np.nan, index=calls.index, dtype=float)
    for model, d in calls.groupby("model"):
        out.loc[d.index] = call_cost(table, model, d.n_in, d.n_out)
    return out


def gpu_costs(calls: pd.DataFrame, gpu_hour_usd: float) -> pd.Series:
    return calls.gpu_s.astype(float) * gpu_hour_usd / 3600


def flops(calls: pd.DataFrame, params: dict[str, float]) -> pd.Series:
    p = calls.model.map(lambda m: float(params[m]))
    return 2 * p * (calls.n_in.astype(float) + calls.n_out.astype(float))


def cost_all_views(calls: pd.DataFrame, primary: PriceTable, secondary: PriceTable, gpu_hour_usd: float,
                   params: dict[str, float]) -> pd.DataFrame:
    """One column per view for every call: cost_primary, cost_secondary, cost_gpu (USD), cost_flops."""
    return pd.DataFrame({"cost_primary": token_costs(primary, calls),
                         "cost_secondary": token_costs(secondary, calls),
                         "cost_gpu": gpu_costs(calls, gpu_hour_usd),
                         "cost_flops": flops(calls, params)}, index=calls.index)


def retrieval_cost(view: str, primary: PriceTable, secondary: PriceTable, gpu_hour_usd: float,
                   retrieval_s: float) -> float:
    return {"primary": primary.retrieval_usd, "secondary": secondary.retrieval_usd,
            "gpu": retrieval_s * gpu_hour_usd / 3600, "flops": 0.0}[view]


def budgets(c_ref: float, train_range, test_grid) -> dict:
    """Budget grid in USD from multiples of c_ref (plan Stage 5, step 6)."""
    lo, hi = train_range
    return {"c_ref": c_ref, "train_usd": [lo * c_ref, hi * c_ref], "test_usd": [m * c_ref for m in test_grid],
            "train_mult": [lo, hi], "test_mult": list(test_grid)}


def sample_budget(rng: np.random.Generator, c_ref: float, train_range) -> float:
    """B_0 ~ U[lo, hi] x c_ref for one training episode."""
    lo, hi = train_range
    return float(rng.uniform(lo, hi) * c_ref)


__all__ = ["VIEWS", "call_cost", "token_costs", "gpu_costs", "flops", "cost_all_views", "retrieval_cost",
           "budgets", "sample_budget"]
