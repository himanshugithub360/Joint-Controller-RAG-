# ====================================================================================================
# Stage 5: Cost model, price table and budgets
# Source: tests/test_cost.py (reference copy; the code that runs is the original)
# Role in this stage: Costs add up over calls; changing the price file changes costs and nothing else.
# ====================================================================================================

"""Stage 5 cost model: additivity, price-file isolation, budgets."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from budgetrag.config import load_config, repo_path
from budgetrag.cost.model import budgets, call_cost, cost_all_views, flops, sample_budget, token_costs
from budgetrag.cost.prices import PriceTable, load_prices, save_prices

T = PriceTable(name="t", retrieval_usd=1e-5, models={"a": (0.1, 1.0), "b": (0.2, 2.0)})


def calls():
    return pd.DataFrame({"model": ["a", "b", "a", "b"], "n_in": [100, 200, 0, 50],
                         "n_out": [10, 20, 5, 0], "gpu_s": [0.1, 0.4, 0.05, 0.02]})


def test_call_cost_linear():
    assert call_cost(T, "a", 1e6, 0) == pytest.approx(0.1)
    assert call_cost(T, "a", 0, 1e6) == pytest.approx(1.0)
    assert call_cost(T, "b", 300, 40) == pytest.approx(call_cost(T, "b", 100, 10) + call_cost(T, "b", 200, 30))


def test_additive_over_calls():
    c = calls()
    per_call = token_costs(T, c)
    merged = sum(call_cost(T, m, d.n_in.sum(), d.n_out.sum()) for m, d in c.groupby("model"))
    assert per_call.sum() == pytest.approx(merged)


def test_price_file_changes_only_costs(tmp_path):
    c = calls()
    t2 = dataclasses.replace(T, models={"a": (0.3, 3.0), "b": (0.2, 2.0)})
    v1 = cost_all_views(c, T, T, 0.35, {"a": 1e9, "b": 2e9})
    v2 = cost_all_views(c, t2, T, 0.35, {"a": 1e9, "b": 2e9})
    assert (v1.cost_primary[c.model == "a"] * 3).round(12).tolist() == v2.cost_primary[c.model == "a"].round(12).tolist()
    assert v1.cost_primary[c.model == "b"].tolist() == v2.cost_primary[c.model == "b"].tolist()
    for col in ("cost_secondary", "cost_gpu", "cost_flops"):
        assert v1[col].tolist() == v2[col].tolist()
    p = tmp_path / "t.yaml"
    save_prices(p, t2)
    assert load_prices(p).models == t2.models


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        call_cost(T, "c", 1, 1)


def test_flops_and_gpu_views():
    c = calls()
    f = flops(c, {"a": 1e9, "b": 2e9})
    assert f.iloc[0] == pytest.approx(2 * 1e9 * 110)
    v = cost_all_views(c, T, T, 3600.0, {"a": 1, "b": 1})
    assert v.cost_gpu.tolist() == pytest.approx(c.gpu_s.tolist())     # 3600 USD/h = 1 USD per GPU-second


def test_budgets():
    g = budgets(2.0, [0.5, 12], [0.5, 1, 2, 4, 8, 12])
    assert g["test_usd"] == [1, 2, 4, 8, 16, 24] and g["train_usd"] == [1, 24]
    rng = np.random.default_rng(0)
    xs = [sample_budget(rng, 2.0, [0.5, 12]) for _ in range(1000)]
    assert min(xs) >= 1 and max(xs) <= 24


CFG = load_config()


def test_price_files_cover_the_tiers():
    sec = load_prices(repo_path(CFG.cost.secondary))
    models = set(CFG.models.tiers.values()) | {CFG.models.helper}
    assert models <= set(sec.models)
    prim = repo_path(CFG.cost.primary)
    if prim.exists():
        p = load_prices(prim)
        assert models <= set(p.models)
        assert p.retrieval_usd == pytest.approx(sec.retrieval_usd, rel=1e-3)
        assert all(o > i > 0 for i, o in p.models.values())      # output tokens cost more than input tokens
        sizes = sorted(p.models, key=lambda m: CFG.cost.params[m])
        assert [p.models[m][1] for m in sizes] == sorted(p.models[m][1] for m in sizes)   # bigger -> pricier
