# ====================================================================================================
# Stage 11: PPO-Lagrangian in the simulator
# Source: src/budgetrag/controller/omnisafe_env.py (reference copy; the code that runs is the original)
# Role in this stage: Registers the cache simulator as an OmniSafe environment (reward F1, cost c_t / B_0).
# ====================================================================================================

"""The cache simulator as an OmniSafe environment (plan Stage 11, step 1).

Reward = F1 at the ANSWER step, 0 otherwise. Cost = c_t / B_0 at every step (the root's tentative
answer is charged with the first step, as in VecBudgetRAGEnv), so an episode's cost is the share of
its budget it spent and OmniSafe's cost limit is directly beta.

Two adaptations make a discrete, masked action space fit OmniSafe 0.5, whose buffers, wrappers
and actor interface only handle Box spaces:
  actions       a one-hot vector in Box(-1, 1, (5,)); the environment takes its argmax. OmniSafe's
                ActionScale wrapper maps [-1, 1] onto the space's bounds, which is the identity here.
  observations  the 84 features followed by the 5-bit action mask of that state (89 in all), so
                the mask travels with the observation through OmniSafe's rollout and buffer and the
                actor applies it before sampling (budgetrag.controller.ppo_lag.MaskedActor).
Observation normalisation must be off (the features are already standardised; the mask bits must
stay 0/1).

OmniSafe builds environments by name with only keyword settings, so the cache arrays, the mask
and c_ref are handed over beforehand with configure().
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import torch
from gymnasium import spaces
from omnisafe.envs.core import CMDP, env_register, env_unregister

from budgetrag.env.sim import VecBudgetRAGEnv

ENV_ID = "BudgetRAG-v0"
_CTX: dict[str, Any] = {}


def configure(arrays, mask, c_ref: float, train_range=(0.5, 12.0), obs_noise: float = 0.0) -> None:
    """Set the cache the next BudgetRAGCMDP instances simulate. obs_noise: standard deviation of Gaussian
    noise added to the node features (not the two budget features or the mask) of every training
    observation, a regulariser against memorising the training questions (features are standardised)."""
    _CTX.clear()
    _CTX.update(arrays=arrays, mask=mask, c_ref=float(c_ref), train_range=tuple(train_range),
                obs_noise=float(obs_noise))


def obs_with_mask(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, mask.astype(np.float32)], axis=-1)


class BudgetRAGCMDP(CMDP):
    _support_envs: ClassVar[list[str]] = [ENV_ID]
    need_auto_reset_wrapper = False      # VecBudgetRAGEnv restarts finished episodes itself
    need_time_limit_wrapper = False      # every episode ends within max_depth + 1 steps

    def __init__(self, env_id: str, num_envs: int = 1, device: str | torch.device = "cpu", **kwargs: Any) -> None:
        super().__init__(env_id)
        if not _CTX:
            raise RuntimeError("call budgetrag.controller.omnisafe_env.configure(...) first")
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self.env = VecBudgetRAGEnv(_CTX["arrays"], _CTX["mask"], _CTX["c_ref"], num_envs=self._num_envs,
                                   train_range=_CTX["train_range"])
        self.n_actions = int(self.env.single_action_space.n)
        self.feat_dim = int(self.env.obs_dim)
        self._observation_space = spaces.Box(-np.inf, np.inf, (self.feat_dim + self.n_actions,), np.float32)
        self._action_space = spaces.Box(-1.0, 1.0, (self.n_actions,), np.float32)
        self._metadata = {}
        self.obs_noise = float(_CTX.get("obs_noise", 0.0))
        self._stats = np.zeros(4)            # finished episodes, F1 sum, spent / B_0 sum, over-budget count

    def pop_stats(self) -> dict[str, float]:
        """Training episodes finished since the last call: count, mean F1, mean spend / B_0, over-budget share."""
        n, f1, frac, over = self._stats
        self._stats = np.zeros(4)
        d = max(n, 1.0)
        return {"episodes": int(n), "f1": f1 / d, "spend_frac": frac / d, "over": over / d}

    @property
    def max_episode_steps(self) -> int:
        return self.env.max_depth + 1

    def _t(self, x, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(x, dtype=dtype, device=self._device)

    def _noisy(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_noise > 0:
            obs = obs.copy()
            obs[:, :-2] += self.obs_noise * self.env.rng.standard_normal(obs[:, :-2].shape, dtype=np.float32)
        return obs

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._t(obs_with_mask(self._noisy(obs), info["mask"])), {}

    def step(self, action: torch.Tensor):
        act = action.detach().cpu().numpy().reshape(self._num_envs, self.n_actions).argmax(-1)
        obs, reward, term, trunc, info = self.env.step(act)
        f = info["final"]
        cost = info["cost"] / f["budget"]          # B_0 of the episode the step belonged to
        d = f["done"]
        if d.any():
            self._stats += [d.sum(), f["f1"][d].sum(), (f["cost"][d] / f["budget"][d]).sum(), f["over"][d].sum()]
        return (self._t(obs_with_mask(self._noisy(obs), info["mask"])), self._t(reward), self._t(cost),
                self._t(term), self._t(trunc), {})

    def set_seed(self, seed: int) -> None:
        self.env.rng = np.random.default_rng(seed)

    def render(self) -> Any:
        return None

    def close(self) -> None:
        pass


def register() -> None:
    """Register BudgetRAGCMDP with OmniSafe (idempotent)."""
    try:
        env_register(BudgetRAGCMDP)
    except Exception:            # already registered in this process
        env_unregister(BudgetRAGCMDP)
        env_register(BudgetRAGCMDP)


__all__ = ["ENV_ID", "BudgetRAGCMDP", "configure", "obs_with_mask", "register"]
