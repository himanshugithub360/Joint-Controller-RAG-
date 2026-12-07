# ====================================================================================================
# Stage 9: Controller network and action masking
# Source: tests/test_controller.py (reference copy; the code that runs is the original)
# Role in this stage: Probabilities sum to 1, masked actions get 0, gradients reach every head, speed.
# ====================================================================================================

"""Stage 9: controller network and action masking (plan Stage 9, unit tests)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from budgetrag.controller import N_ACTIONS, OBS_DIM, ControllerNet, n_params

# every mask the simulator can produce: RETRIEVE pair allowed or not, any non-empty subset of tiers
MASKS = torch.tensor([[r, r, s, m, l] for r in (0, 1) for s in (0, 1) for m in (0, 1) for l in (0, 1)
                      if r or s or m or l], dtype=torch.bool)


def net(seed=0):
    torch.manual_seed(seed)
    return ControllerNet()


def batch(n=4096, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, OBS_DIM, generator=g)
    mask = MASKS[torch.randint(len(MASKS), (n,), generator=g)]
    return obs, mask


def test_shapes_and_parameter_count():
    m = net()
    obs, mask = batch(32)
    logp, vr, vc = m(obs, mask)
    assert logp.shape == (32, N_ACTIONS) and vr.shape == (32,) and vc.shape == (32,)
    print(f"parameters: {n_params(m):,}")
    assert 80_000 <= n_params(m) <= 120_000          # "about 0.1M"


def test_probabilities_sum_to_one_over_allowed_and_masked_are_zero():
    m = net()
    obs, mask = batch()
    p = m(obs, mask)[0].exp()
    assert torch.allclose((p * mask).sum(-1), torch.ones(len(p)), atol=1e-5)
    assert torch.all(p[~mask] == 0)                  # exactly zero, not just small
    assert torch.isfinite(m(obs, mask)[0][mask]).all()


def test_whole_branch_masked_stays_valid():
    m = net()
    obs = torch.randn(64, OBS_DIM) * 10
    for mask in ([0, 0, 1, 1, 1], [1, 1, 0, 0, 0], [0, 0, 0, 1, 0], [1, 0, 0, 0, 0]):
        mk = torch.tensor(mask, dtype=torch.bool).expand(64, -1)
        p = m(obs, mk)[0].exp()
        assert torch.allclose(p.sum(-1), torch.ones(64), atol=1e-5) and torch.all(p[:, ~mk[0]] == 0)
        a = m.act(obs, mk)
        assert mk[torch.arange(64), a].all()


def test_combination_is_the_factored_product():
    stop, k, tier = torch.randn(5, 2), torch.randn(5, 2), torch.randn(5, 3)
    p = ControllerNet.combine(stop, k, tier).exp()
    ps, pk, pt = stop.softmax(-1), k.softmax(-1), tier.softmax(-1)
    want = torch.cat([ps[:, :1] * pk, ps[:, 1:] * pt], -1)
    assert torch.allclose(p, want, atol=1e-6) and torch.allclose(p.sum(-1), torch.ones(5))


def test_initial_policy_close_to_uniform_over_allowed():
    m = net()
    obs, _ = batch(1024)
    p = m(obs, torch.ones(1024, N_ACTIONS, dtype=torch.bool))[0].exp()
    want = torch.tensor([1 / 4, 1 / 4, 1 / 6, 1 / 6, 1 / 6])        # branch 1/2 x (K 1/2 | tier 1/3)
    assert (p - want).abs().max() < 0.02
    p = m(obs, torch.tensor([0, 0, 1, 1, 1], dtype=torch.bool).expand(1024, -1))[0].exp()
    assert (p[:, 2:] - 1 / 3).abs().max() < 0.02


def test_gradients_reach_every_head():
    m = net()
    obs, mask = batch(256)
    logp, vr, vc = m(obs, mask)
    a = m.act(obs, mask)
    loss = -(logp[torch.arange(256), a]).mean() + vr.pow(2).mean() + vc.pow(2).mean()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_works_on_simulator_observations():
    from test_env import C_REF, synthetic, upper_mask
    from budgetrag.env import VecBudgetRAGEnv
    a = synthetic(Q=64)
    a.features = np.random.default_rng(0).normal(size=(64, len(a.paths), 82)).astype(np.float32)
    env = VecBudgetRAGEnv(a, upper_mask(a), C_REF, num_envs=64, seed=0)
    obs, info = env.reset(options={"qidx": np.arange(64), "budget": np.full(64, 3.0)})
    m = net()
    for _ in range(env.max_depth + 1):
        if env.all_done():
            break
        act = m.act(torch.as_tensor(obs), torch.as_tensor(info["mask"])).numpy()
        obs, r, term, _, info = env.step(act)          # raises if a masked action were taken
    assert env.all_done()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (run on Kaggle: kaggle/run_stage9.sh)")
def test_forward_4096_under_5ms_on_gpu():
    m = net().cuda().eval()
    obs, mask = batch()
    obs, mask = obs.cuda(), mask.cuda()
    with torch.no_grad():
        for _ in range(20):
            m(obs, mask)
        torch.cuda.synchronize()
        n, t0 = 200, time.perf_counter()
        for _ in range(n):
            m(obs, mask)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1e3
    print(f"forward pass of 4,096 observations: {ms:.3f} ms on {torch.cuda.get_device_name()}")
    assert ms < 5.0


def test_forward_4096_cpu_timing_reported():
    m = net().eval()
    obs, mask = batch()
    with torch.no_grad():
        m(obs, mask)
        t0 = time.perf_counter()
        for _ in range(20):
            m(obs, mask)
    print(f"forward pass of 4,096 observations on CPU: {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms")
