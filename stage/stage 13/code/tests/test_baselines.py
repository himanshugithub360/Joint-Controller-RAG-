# ====================================================================================================
# Stage 13: Baselines
# Source: tests/test_baselines.py (reference copy; the code that runs is the original)
# Role in this stage: Fallback rule, fixed plans, confidence stop, cascade, restricted masks, RouteLLM wiring.
# ====================================================================================================

"""Stage 13: cache baselines (policies, fallback, cascade, restricted masks, RouteLLM wiring)."""

from __future__ import annotations

import numpy as np
import pytest

from budgetrag.baselines import ConfidenceStop, PlanPolicy, RestrictedMask, cascade_frame, curve, episodes, with_fallback
from budgetrag.baselines import routellm as rl
from budgetrag.config import load_config, repo_path
from budgetrag.env import oracle
from test_env import C_REF, synthetic, upper_mask

MULTS = [0.5, 1, 2, 4, 8, 12]
nK = 2


def test_fallback_keeps_allowed_actions_and_steps_down_a_tier():
    m = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 1, 0], [0, 0, 1, 0, 0], [1, 0, 0, 0, 0]], dtype=bool)
    want = np.array([0, 0, 4, 1])
    tier = np.array([2, 2, 2, 1])
    got = with_fallback(m, want, tier, nK)
    assert got.tolist() == [0, 3, 2, 0]
    assert m[np.arange(4), got].all()


def test_fixed_plans_match_the_cache_when_the_budget_is_large():
    a = synthetic()
    m = upper_mask(a)
    big = 1e6
    df = episodes(a, m, C_REF, PlanPolicy(3, 1, 2, len(a.qids)), [big])
    n = a.paths.index("5-5-5")
    assert np.allclose(df.f1, a.f1[:, n, 2])
    assert np.allclose(df.cost, a.reach[:, n] + a.ans_cost[:, n, 2])
    # under a hard budget the plan is cut short by the mask instead of overspending
    c = curve(episodes(a, m, C_REF, PlanPolicy(3, 1, 2, len(a.qids)), MULTS))
    assert max(c["over"]) == 0.0                        # upper-bound mask: allowed actions never overspend
    assert c["depth"][0] < c["depth"][-1] == 3 and c["cost"][0] <= 0.5 + 1e-9


def test_confidence_stop_answers_at_the_first_confident_node():
    a = synthetic()
    m = upper_mask(a)
    tau = float(np.median(a.tent_logprob))
    df = episodes(a, m, C_REF, ConfidenceStop(tau, 0, 1), [1e6])
    path = ["", "3", "3-3", "3-3-3"]
    want = []
    for q in range(len(a.qids)):
        d = next((i for i, p in enumerate(path[:3]) if a.tent_logprob[q, a.paths.index(p)] >= tau), 3)
        want.append(d)
    assert df.depth.tolist() == want
    lo = curve(episodes(a, m, C_REF, ConfidenceStop(-1e9, 0, 1), [1e6]))
    assert lo["depth"][0] == 0


def test_cascade_pays_every_call_and_keeps_the_last_answer():
    a = synthetic()
    m = upper_mask(a)
    lp = np.random.default_rng(1).normal(-1, 0.5, a.shape)
    n = a.paths.index("3")
    never = cascade_frame(a, m, C_REF, lp, 1, 0, (-1e9, -1e9), [1e6])     # S always confident
    assert (never.tier == "S").all() and np.allclose(never.cost, a.reach[:, n] + a.ans_cost[:, n, 0])
    full = cascade_frame(a, m, C_REF, lp, 1, 0, (1e9, 1e9), [1e6])        # never confident -> S, M and L
    assert (full.tier == "L").all() and (full.calls == 3).all()
    assert np.allclose(full.cost, a.reach[:, n] + a.ans_cost[:, n].sum(1))
    assert np.allclose(full.f1, a.f1[:, n, 2])
    tight = cascade_frame(a, m, C_REF, lp, 1, 0, (1e9, 1e9), [1.0])
    assert (tight.cost <= 1.0 + 1e-9).all()                             # an unaffordable tier is not called


def test_restricted_masks_limit_the_oracle_and_the_policy():
    a = synthetic()
    base = upper_mask(a)
    tier_m = RestrictedMask(base, tier=1)
    for mult in (0.5, 2, 12):
        o = oracle(a, mult, tier_m, respect_mask=True)
        assert set(o["tier"].tolist()) <= {1}
        assert (o["f1"] <= oracle(a, mult, base, respect_mask=True)["f1"] + 1e-9).all()
    dep = RestrictedMask(base, depth=2, k=1)
    o = oracle(a, 1e6, dep, respect_mask=True)
    assert set(np.asarray(a.paths, dtype=object)[o["node"]].tolist()) == {"5-5"}
    al = dep.allowed(np.array([0, 1, 2, 3]), np.full(4, 1e6), 3)
    assert al[:2, :nK].tolist() == [[False, True], [False, True]] and not al[:2, nK:].any()
    assert not al[2:, :nK].any() and al[2:, nK:].all()


def test_routellm_battles_scores_and_routing():
    f1 = np.array([[0, 1, 1], [1, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=float)
    b = rl.battles(f1, ["S", "M", "L"])
    winners = {(r["idx"], r["model_b"]): r["model_a"] for r in b}
    names = rl.tier_names(["S", "M", "L"])
    assert winners[(0, names[0])] == names[1] and winners[(1, names[2])] == names[0] and winners[(2, names[1])] == names[2]
    assert winners[(3, names[1])] == names[0]                          # all wrong: the cheapest tier is preferred
    s = np.array([[0.0, 2.0, 4.0], [0.0, -1.0, 5.0], [3.0, 0.0, 0.0]])
    assert rl.route(s, 0.5).tolist() == [2, 0, 0]
    assert rl.route(s, 0.99).tolist() == [0, 0, 0]


def test_routellm_trains_with_its_own_code():
    tp = repo_path(load_config([]).paths.third_party) / "RouteLLM"
    if not (tp / "routellm").exists():
        pytest.skip("third_party/RouteLLM not fetched")
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(60, 16)).astype(np.float32)
    f1 = (rng.random((60, 3)) < [0.2, 0.5, 0.7]).astype(float)
    import budgetrag.baselines.routellm as mod
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        ck = mod.train(emb, rl.battles(f1, ["S", "M", "L"]), ["S", "M", "L"], tp.parent, Path(d), log=lambda *_: None)
    s = rl.scores(ck, emb)
    assert s.shape == (60, 3) and np.isfinite(s).all() and 0 <= ck["held_out_acc"] <= 1
