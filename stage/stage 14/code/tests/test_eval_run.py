# ===================================================================================
# Stage 14: Evaluation runs and experiments
# Source: tests/test_eval_run.py (reference copy; the code that runs is the original)
# Role in this stage: Variant networks, the no-mask table and the row format.
# ===================================================================================

"""Stage 14: controller variants (E2 / E4) and the per-question evaluation rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from budgetrag.controller.bc import evaluate, greedy_policy, optimal_sets, train
from budgetrag.controller.net import ControllerNet
from budgetrag.controller.variants import DropNet, SeparateTrunkNet, load_variant, make_net, no_mask_table
from budgetrag.eval.run import ROW_COLS, PathStats, run_policy
from test_bc import MULTS, arrays
from test_env import C_REF, upper_mask


def test_dropnet_ignores_the_dropped_columns():
    torch.manual_seed(0)
    net = make_net("shared", 84, drop_cols=[82, 83])
    x = torch.randn(5, 84)
    y = x.clone()
    y[:, 82:] = torch.randn(5, 2) * 10
    m = torch.ones(5, 5, dtype=torch.bool)
    assert torch.allclose(net(x, m)[0], net(y, m)[0])
    assert isinstance(net, DropNet) and net.k.out_features == 2


def test_separate_trunk_has_three_trunks_and_a_valid_masked_distribution():
    net = SeparateTrunkNet(84)
    shared = ControllerNet(84)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(net) > 2.5 * n(shared)
    m = torch.tensor([[False, False, True, True, False]] * 3)
    logp = net(torch.randn(3, 84), m)[0]
    assert torch.allclose(logp.exp().sum(-1), torch.ones(3))
    assert torch.isinf(logp[~m]).all()


def test_no_mask_table_allows_everything_but_retrieving_below_the_tree():
    a = arrays()
    nm = no_mask_table(upper_mask(a))
    allowed = nm.allowed(np.array([0, 1, 2, 3]), np.array([-5.0, 0.0, 1e-9, 1.0]))
    assert allowed[:3].all()
    assert not allowed[3, :2].any() and allowed[3, 2:].all()


def test_variant_checkpoint_round_trip_and_bc_with_net_fn():
    a = arrays(Q=60)
    m = upper_mask(a)
    d = optimal_sets(a, m, C_REF, np.full(len(a.qids), 3 * C_REF))
    net, hist, best = train(d, 0, epochs=2, batch=256, net_fn=lambda dim, p: make_net("separate", dim, [0, 1], p))
    ck = {"state_dict": net.state_dict(), "obs_dim": 84, "net": "separate", "drop_cols": [0, 1]}
    again = load_variant(ck)
    x, mk = torch.randn(4, 84), torch.ones(4, 5, dtype=torch.bool)
    assert torch.allclose(net.eval()(x, mk)[0], again(x, mk)[0])
    assert 0 <= evaluate(again, a, m, C_REF, MULTS)["auc"] <= 1


def test_rows_have_the_plan_columns_and_consistent_values():
    a = arrays(Q=40)
    m = upper_mask(a)
    Q, N, T = a.shape
    st = PathStats(h_in=np.ones((Q, N)), h_out=np.ones((Q, N)), h_wall=np.zeros((Q, N)), h_calls=a.depth[None, :] + 1.0
                   + np.zeros((Q, N)), a_in=np.ones((Q, N, T)), a_out=np.ones((Q, N, T)), a_wall=np.zeros((Q, N, T)))
    ds = pd.Series("nq", index=a.qids)
    torch.manual_seed(0)
    df = run_policy(a, m, C_REF, greedy_policy(ControllerNet(84).eval()), [0.5, 2], st, ds, 0.25,
                    method="x", mid="x", family="x")
    assert list(df.columns) == ROW_COLS and len(df) == 2 * Q
    assert set(df.budget) == {0.5, 2.0}
    assert (df.f1_hard <= df.f1).all() and ((df.f1_hard == 0) | ~df.violated).all()
    assert (df.calls == df.depth + 2).all()
    assert df.latency_ms.to_numpy() == pytest.approx(250.0 * df.depth.to_numpy())
