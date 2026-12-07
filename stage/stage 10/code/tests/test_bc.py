# =============================================================================
# Stage 10: Behaviour cloning
# Source: tests/test_bc.py (reference copy; the code that runs is the original)
# Role in this stage: BC data, set labels, the loss, evaluation and the AUC.
# =============================================================================

"""Stage 10: behaviour-cloning data, set-valued oracle labels, the loss, evaluation and the AUC."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from budgetrag.controller.bc import BCData, action_accuracy, evaluate, optimal_sets, oracle_labels, replay, train
from budgetrag.env import oracle
from budgetrag.eval.curves import auc, fixed_curves, fixed_strategies
from test_env import C_REF, synthetic, upper_mask

MULTS = [0.5, 1, 2, 4, 8, 12]


def arrays(Q=120, seed=0):
    a = synthetic(Q, seed)
    a.features = np.random.default_rng(seed).normal(size=(Q, len(a.paths), 82)).astype(np.float32)
    return a


def test_auc_is_budget_weighted_mean_f1():
    assert auc(MULTS, [0.4] * 6) == pytest.approx(0.4)
    # linear in log2(budget): the area is the mean of the end points
    x = np.log2(MULTS)
    y = 0.1 + 0.05 * (x - x[0])
    assert auc(MULTS, y) == pytest.approx((y[0] + y[-1]) / 2)
    assert auc(MULTS[::-1], y[::-1]) == pytest.approx(auc(MULTS, y))


def test_fixed_strategies_cover_b1_to_b3():
    a = arrays()
    ids = [s[0] for s in fixed_strategies(a)]
    assert ids.count("B1") == 3 and ids.count("B2") == 6 and ids.count("B3") == 6
    rows = fixed_curves(a, C_REF, MULTS)
    for r in rows:
        assert all(0 <= f <= 1 for f in r["f1"]) and np.all(np.diff(r["f1"]) >= -1e-12)   # more budget never hurts


def test_replay_gives_one_tuple_per_step_with_allowed_actions():
    a, m = arrays(), None
    m = upper_mask(a)
    lab = oracle_labels(a, m, C_REF, [1, 3])
    d = replay(a, m, C_REF, lab["qidx"], lab["budget"], lab["actions"])
    assert len(d) == sum(len(x) for x in lab["actions"])
    assert d.mask[np.arange(len(d)), d.action].all()
    assert d.obs.shape[1] == 84 and np.isfinite(d.obs).all()
    first = d.step == 0
    assert (np.sort(d.episode[first]) == np.arange(len(lab["actions"]))).all()


def test_optimal_sets_are_allowed_contain_the_oracle_and_lead_to_the_best_f1():
    a = arrays()
    m = upper_mask(a)
    for mult in (0.8, 2.0, 6.0):
        b0 = np.full(len(a.qids), mult * C_REF)
        d = optimal_sets(a, m, C_REF, b0)
        o = oracle(a, b0, m, respect_mask=True)
        assert d.target.any(1).all() and not (d.target & ~d.mask).any()
        on = d.action >= 0
        assert d.target[np.flatnonzero(on), d.action[on]].all()            # the oracle's own action is optimal
        roots = d.step == 0
        assert set(d.episode[roots]) == set(np.flatnonzero(o["f1"] > 0))  # F1 = 0 questions are skipped
        # following any optimal action from the root always ends on an answer with the oracle's F1
        rng = np.random.default_rng(0)
        row = {(int(q), int(n)): i for i, (q, n) in enumerate(zip(d.episode, d.node))}
        for q in np.unique(d.episode)[:60]:
            n = 0
            for _ in range(a.max_depth + 1):
                act = int(rng.choice(np.flatnonzero(d.target[row[(int(q), n)]])))
                if act >= len(a.k_choices):
                    t = act - len(a.k_choices)
                    assert a.f1[q, n, t] == pytest.approx(o["f1"][q])
                    assert a.reach[q, n] + a.ans_cost[q, n, t] <= b0[q] * (1 + 1e-9)
                    break
                n = int(a.child[n, act])
            else:
                pytest.fail("no answer within max_depth + 1 steps")


def test_set_loss_equals_cross_entropy_for_single_actions_and_learns():
    a = arrays(Q=200)
    m = upper_mask(a)
    lab = oracle_labels(a, m, C_REF, [0.8, 2, 6])
    d = replay(a, m, C_REF, lab["qidx"], lab["budget"], lab["actions"])
    one = np.zeros_like(d.mask)
    one[np.arange(len(d)), d.action] = True
    ds = BCData(obs=d.obs, mask=d.mask, action=d.action, episode=d.episode, step=d.step, target=one)
    _, h1, _ = train(d, 0, epochs=3, batch=256, log=lambda *_: None)
    _, h2, _ = train(ds, 0, epochs=3, batch=256, log=lambda *_: None)
    assert [x["train_loss"] for x in h1] == pytest.approx([x["train_loss"] for x in h2], rel=1e-5)
    assert h1[-1]["train_loss"] < h1[0]["train_loss"]


def test_training_keeps_the_best_validation_epoch_and_greedy_policy_respects_the_mask():
    a = arrays(Q=150)
    m = upper_mask(a)
    sets = optimal_sets(a, m, C_REF, np.full(len(a.qids), 3 * C_REF))
    seen = []

    def validate(net):
        ev = evaluate(net, a, m, C_REF, MULTS)      # the simulator raises on a masked action
        seen.append(ev["auc"])
        assert ev["over"] == 0.0                    # upper-bound mask estimates: never over budget
        return {"auc": ev["auc"]}

    net, hist, best = train(sets, 1, epochs=4, batch=256, validate=validate, log=lambda *_: None)
    assert best == int(np.argmax(seen)) + 1
    assert evaluate(net, a, m, C_REF, MULTS)["auc"] == pytest.approx(seen[best - 1])
    acc = action_accuracy(net, sets)
    assert 0 <= acc["set_acc"] <= 1 and 0 <= acc["acc"] <= 1
    torch.manual_seed(0)
