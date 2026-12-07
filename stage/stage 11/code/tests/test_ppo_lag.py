# ===============================================================================================
# Stage 11: PPO-Lagrangian in the simulator
# Source: tests/test_ppo_lag.py (reference copy; the code that runs is the original)
# Role in this stage: The OmniSafe environment, the masked policy adapter and a short PPOLag run.
# ===============================================================================================

"""Stage 11: the simulator as an OmniSafe environment, the masked policy adapter and PPO-Lagrangian."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("omnisafe")

from budgetrag.controller import ControllerNet  # noqa: E402
from budgetrag.controller import omnisafe_env  # noqa: E402
from budgetrag.controller.bc import evaluate  # noqa: E402
from budgetrag.controller.ppo_lag import MaskedActor, run  # noqa: E402
from test_bc import MULTS, arrays  # noqa: E402
from test_env import C_REF, upper_mask  # noqa: E402


def make_env(a, m, n=64, seed=0):
    omnisafe_env.configure(a, m, C_REF, (0.5, 12.0))
    env = omnisafe_env.BudgetRAGCMDP(omnisafe_env.ENV_ID, num_envs=n)
    env.set_seed(seed)
    return env


def test_env_observation_carries_the_mask_and_cost_sums_to_spend_over_budget():
    a = arrays()
    m = upper_mask(a)
    env = make_env(a, m)
    obs, _ = env.reset()
    assert obs.shape == (64, 84 + 5)
    assert (obs[:, 84:] == torch.as_tensor(env.env.mask_now, dtype=torch.float32)).all()
    rng = np.random.default_rng(0)
    ep_cost = np.zeros(64)
    finished = []
    for _ in range(40):
        mask = obs[:, 84:].numpy() > 0.5
        act = np.array([rng.choice(np.flatnonzero(r)) for r in mask])
        onehot = torch.nn.functional.one_hot(torch.as_tensor(act), 5).float()
        obs, r, c, term, trunc, _ = env.step(onehot)
        ep_cost += c.numpy()
        for i in np.flatnonzero(term.numpy() > 0):
            finished.append(ep_cost[i])
            ep_cost[i] = 0.0
    st = env.pop_stats()
    assert st["episodes"] == len(finished) > 50
    assert np.mean(finished) == pytest.approx(st["spend_frac"], rel=1e-6)
    assert st["over"] == 0.0 and 0 < st["spend_frac"] <= 1


def test_actor_never_samples_a_masked_action_and_log_prob_matches_the_net():
    a = arrays()
    m = upper_mask(a)
    env = make_env(a, m, n=256)
    obs, _ = env.reset()
    torch.manual_seed(0)
    net = ControllerNet(obs_dim=84)
    actor = MaskedActor(net, 84)
    for _ in range(4):
        act = actor.predict(obs)
        assert (act.sum(-1) == 1).all()
        assert (obs[:, 84:][act.bool()] == 1).all()
        lp = actor.log_prob(act)
        ref = net(obs[:, :84], obs[:, 84:] > 0.5)[0].gather(1, act.argmax(-1, keepdim=True)).squeeze(1)
        assert torch.allclose(lp, ref, atol=1e-5)
        obs = env.step(act)[0]
    assert actor.predict(obs[0]).shape == (5,)          # one observation (OmniSafe's end-of-epoch bootstrap)


@pytest.mark.parametrize("algo", ["PPOLag", "CPPOPID"])
def test_ppo_lag_trains_evaluates_and_keeps_the_best_epoch(tmp_path, algo):
    a = arrays(Q=150)
    m = upper_mask(a)
    torch.manual_seed(0)
    bc = ControllerNet(obs_dim=84).state_dict()
    seen = []

    def validate(net):
        ev = evaluate(net, a, m, C_REF, MULTS)
        seen.append(ev["auc"])
        return {"auc": ev["auc"], "val_over": ev["over"]}

    net, hist, info = run(a, m, C_REF, bc, 0, algo=algo, num_envs=32, steps_per_epoch=32 * 8, epochs=4,
                          update_iters=2, batch=64, eval_every=2, validate=validate, threads=1,
                          log_dir=str(tmp_path), cost_window=200, log=lambda *_: None)
    assert [h["epoch"] for h in hist] == [0, 1, 2, 3, 4]
    assert len(seen) == 3                                      # BC start, epochs 2 and 4
    assert info["best_epoch"] in (2, 4) and info["best_auc"] == pytest.approx(max(seen[1:]))
    assert evaluate(net, a, m, C_REF, MULTS)["auc"] == pytest.approx(info["best_auc"])
    for h in hist[1:]:
        assert h["episodes"] > 0 and 0 <= h["train_spend"] <= 1 and h["train_over"] == 0.0
        assert np.isfinite(h["lambda"]) and h["lambda"] >= 0
    assert hist[1]["entropy_coef"] == pytest.approx(0.01) and hist[4]["entropy_coef"] == pytest.approx(0.001)


def test_critic_warmup_leaves_the_bc_policy_unchanged(tmp_path):
    a = arrays(Q=100)
    m = upper_mask(a)
    torch.manual_seed(1)
    bc = ControllerNet(obs_dim=84).state_dict()
    net, hist, _ = run(a, m, C_REF, bc, 1, num_envs=32, steps_per_epoch=32 * 4, epochs=2, update_iters=2, batch=64,
                       critic_warmup=2, threads=1, log_dir=str(tmp_path), cost_window=100, log=lambda *_: None)
    for k, v in bc.items():
        assert torch.equal(net.state_dict()[k], v), k
    assert all(h["actor_lr"] == 0.0 for h in hist)
