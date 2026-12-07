# ====================================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: tests/test_env.py (reference copy; the code that runs is the original)
# Role in this stage: Budget never exceeded under the mask, episodes end within 4 steps, oracle >= every fixed path.
# ====================================================================================================

"""Stage 7: simulator, mask and oracle (plan Stage 7, step 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from budgetrag.cache import tree
from budgetrag.config import load_config, repo_path
from budgetrag.env import (BudgetRAGEnv, CacheArrays, MaskTable, RandomPolicy, VecBudgetRAGEnv, gate_policies,
                           oracle, rollout)
from budgetrag.env.arrays import from_frame, node_table
from budgetrag.env.mask import mask_rows

K, TIERS, D = [3, 5], ["S", "M", "L"], 3
C_REF = 1.0


def synthetic(Q=200, seed=0) -> CacheArrays:
    """Random cache: tier answer cost grows with tier and depth, retrieval steps ~0.3-0.6 c_ref."""
    rng = np.random.default_rng(seed)
    paths, idx, depth, child, parent, via = node_table(K, D)
    N, T = len(paths), len(TIERS)
    step = np.zeros((Q, N))
    step[:, 0] = rng.uniform(0.01, 0.03, Q)
    for n in range(1, N):
        step[:, n] = rng.uniform(0.3, 0.6, Q) * (1 + 0.2 * via[n])
    reach = np.zeros((Q, N))
    for n in range(N):
        reach[:, n] = step[:, n] + (reach[:, parent[n]] if parent[n] >= 0 else 0)
    ans = rng.uniform(0.5, 1.0, (Q, N, T)) * np.array([0.1, 0.4, 1.2]) * (1 + 0.3 * depth)[None, :, None]
    f1 = (rng.random((Q, N, T)) < 0.2 + 0.1 * np.arange(T) + 0.05 * depth[None, :, None]).astype(np.float32)
    return CacheArrays(qids=np.array([f"q{i}" for i in range(Q)], dtype=object), paths=paths, depth=depth,
                       child=child, parent=parent, via=via, k_choices=K, tiers=TIERS, view="primary",
                       f1=f1, em=f1.copy(), ans_cost=ans, step=step, reach=reach,
                       tent_logprob=rng.normal(-1, 0.3, (Q, N)).astype(np.float32),
                       score_mean=rng.uniform(80, 90, (Q, N)).astype(np.float32), max_depth=D, meta={"split": "syn"})


def upper_mask(a: CacheArrays) -> MaskTable:
    """Mask estimates at the maximum (not a percentile): then an allowed action never overspends."""
    ret = np.stack([[a.step[:, a.child[a.depth == d][:, j]].max() if (a.depth == d).any() and d < D else 0
                     for j in range(len(K))] for d in range(D)])
    ans = np.stack([a.ans_cost[:, a.depth == d].reshape(-1, len(TIERS)).max(0) for d in range(D + 1)])
    return MaskTable(ret=ret, ans=ans, k_choices=K, tiers=TIERS, view="primary")


def test_node_table():
    paths, idx, depth, child, parent, via = node_table(K, D)
    assert len(paths) == 15 and list(depth) == sorted(depth)
    assert (child[depth == D] == -1).all() and (child[depth < D] > 0).all()
    for n in range(1, 15):
        assert tree.child_path(paths[parent[n]], K[via[n]]) == paths[n]


def test_episodes_end_within_four_steps_and_masked_actions_raise():
    a = synthetic()
    m = upper_mask(a)
    for pol in gate_policies(len(K)):
        r = rollout(a, m, C_REF, pol, np.arange(len(a.qids)), 20.0, seed=1)
        assert r["steps"].max() <= D + 1 and not np.isnan(r["f1"]).any()
    env = VecBudgetRAGEnv(a, m, C_REF, num_envs=4)
    obs, info = env.reset(options={"qidx": [0, 1, 2, 3], "budget": 0.01})   # only the fallback ANSWER(S)
    assert (info["mask"] == [[False, False, True, False, False]] * 4).all()
    with pytest.raises(ValueError):
        env.step(np.zeros(4, dtype=int))


def test_cost_never_exceeds_budget_with_upper_bound_estimates():
    a = synthetic()
    m = upper_mask(a)
    cheapest = (a.reach[:, :1] + a.ans_cost[:, 0, :1]).max()
    for b in (cheapest, 0.8, 1.5, 3.0, 6.0):
        for pol in gate_policies(len(K)):
            r = rollout(a, m, C_REF, pol, np.arange(len(a.qids)), b, seed=2)
            assert not r["over"].any(), (b, pol.name)
            assert (r["cost"] <= b + 1e-12).all()


def test_cost_signal_sums_to_episode_cost():
    a = synthetic(Q=50)
    m = upper_mask(a)
    env = VecBudgetRAGEnv(a, m, C_REF, num_envs=50)
    obs, info = env.reset(options={"qidx": np.arange(50), "budget": 5.0})
    pol, rng, acc = RandomPolicy(len(K)), np.random.default_rng(3), np.zeros(50)
    final = np.full(50, np.nan)
    while not env.all_done():
        obs, r, term, _, info = env.step(pol(obs, info["mask"], rng))
        acc += info["cost"]
        final[term] = info["final"]["cost"][term]
    np.testing.assert_allclose(acc, final)


def test_oracle_beats_every_fixed_path_and_is_cheapest_among_ties():
    a = synthetic()
    total = a.reach[:, :, None] + a.ans_cost
    for b in (0.2, 0.7, 1.5, 4.0):
        o = oracle(a, b)
        within = total <= b
        assert (o["f1"][:, None, None] >= np.where(within, a.f1, -1)).all()
        ties = within & (a.f1 == o["f1"][:, None, None])
        has = within.reshape(len(a.qids), -1).any(1)
        assert np.allclose(o["cost"][has], np.where(ties, total, np.inf).reshape(len(a.qids), -1).min(1)[has])
        assert (o["cost"][has] <= b + 1e-9).all() and (o["over"] == ~has).all()


def test_masked_oracle_is_playable_and_not_better_than_oracle():
    a = synthetic()
    m = upper_mask(a)
    for b in (0.5, 1.0, 2.5):
        om, of = oracle(a, b, m, respect_mask=True), oracle(a, b)
        assert (om["f1"] <= of["f1"] + 1e-9).all()
        # replaying the label's actions in the simulator: every action allowed, same F1 and cost
        acts = om["actions"]
        step = [0]
        def follow(obs, mask, rng):
            out = np.array([x[step[0]] if step[0] < len(x) else 2 for x in acts])
            step[0] += 1
            return out
        r = rollout(a, m, C_REF, follow, np.arange(len(a.qids)), b)
        np.testing.assert_allclose(r["f1"], om["f1"])
        np.testing.assert_allclose(r["cost"], om["cost"])


def test_single_env_matches_gymnasium_api():
    a = synthetic(Q=20)
    env = BudgetRAGEnv(a, upper_mask(a), C_REF, budget=3.0)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs) and info["mask"].shape == (5,)
    total, done, n = 0.0, False, 0
    while not done:
        act = int(np.flatnonzero(info["mask"])[-1])
        obs, r, done, trunc, info = env.step(act)
        total += info["cost"]
        n += 1
    assert n <= 4 and info["episode_cost"] == pytest.approx(total)


def test_from_frame_round_trip():
    a = synthetic(Q=5)
    rows = []
    for qi, q in enumerate(a.qids):
        for n, p in enumerate(a.paths):
            for t, tier in enumerate(TIERS):
                rows.append({"qid": q, "path": p, "depth": tree.depth(p), "tier": tier, "f1": a.f1[qi, n, t],
                             "em": a.em[qi, n, t], "answer": "x", "scores": [1.0, 3.0] if p else [],
                             "tentative_logprob": a.tent_logprob[qi, n], "cost_primary": a.ans_cost[qi, n, t],
                             "step_primary": a.step[qi, n], "reach_primary": a.reach[qi, n]})
    df = pd.DataFrame(rows)
    b = from_frame(df, "primary", K, TIERS)
    assert b.max_depth == D and np.allclose(b.ans_cost, a.ans_cost) and np.allclose(b.reach, a.reach)
    assert from_frame(df[df.depth <= 1], "primary", K, TIERS).max_depth == 1
    rows_m = mask_rows(df, 0.95, ("primary",))
    m = MaskTable.from_rows(rows_m, "primary", K, TIERS, D)
    assert m.ret.shape == (D, 2) and m.ans.shape == (D + 1, 3)


CFG = load_config()
PARTIAL = repo_path(CFG.env.outputs) / "partial_val.parquet"
FULL = repo_path(CFG.cache.out) / "val"


@pytest.mark.data
@pytest.mark.skipif(not (PARTIAL.exists() or FULL.exists()), reason="needs the Stage 6 cache or the partial stand-in")
def test_real_cache_simulator_matches_cache_rows():
    """Replaying every (path, tier) in the simulator gives the cache's F1 and reach + answer cost."""
    from budgetrag.env import load_split
    frame = None if FULL.exists() else pd.read_parquet(PARTIAL)
    a = load_split(CFG, "val", "primary", frame=frame)
    big = MaskTable(ret=np.zeros((a.max_depth, 2)), ans=np.zeros((a.max_depth + 1, 3)), k_choices=K, tiers=TIERS,
                    view="primary")
    Q = len(a.qids)
    for n in range(len(a.paths)):
        for t in range(3):
            acts = a.path_actions(n) + [2 + t]
            step = [0]
            def follow(obs, mask, rng):
                out = np.full(Q, acts[min(step[0], len(acts) - 1)])
                step[0] += 1
                return out
            r = rollout(a, big, 1.0, follow, np.arange(Q), 1.0)
            np.testing.assert_allclose(r["f1"], a.f1[:, n, t])
            np.testing.assert_allclose(r["cost"], a.reach[:, n] + a.ans_cost[:, n, t])
