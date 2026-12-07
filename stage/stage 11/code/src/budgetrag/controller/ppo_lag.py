# ================================================================================================
# Stage 11: PPO-Lagrangian in the simulator
# Source: src/budgetrag/controller/ppo_lag.py (reference copy; the code that runs is the original)
# Role in this stage: PPO-Lagrangian on OmniSafe's PPOLag with our masked network as the actor.
# ================================================================================================

"""PPO-Lagrangian in the simulator (plan Stage 11), on OmniSafe's PPOLag (or CPPOPID).

OmniSafe does the rollouts, GAE, the clipped PPO loss, the critic updates and the Lagrange
multiplier; nothing of PPO or the Lagrangian update is written here. What is added:

  MaskedActor        the policy adapter: the Stage-9 ControllerNet (loaded from a BC checkpoint)
                     as OmniSafe's actor. It splits the observation into the 84 features and the
                     5-bit mask (budgetrag.controller.omnisafe_env), applies the mask before
                     sampling and returns the action one-hot.
  ValueCritic        a reward or cost critic: a copy of the same network (BC trunk) read through its
                     reward or cost value head. Each critic has its own copy of the trunk, because
                     OmniSafe keeps separate optimisers for the actor and the two critics.
  MaskedActorCritic  what OmniSafe's ConstraintActorCritic provides (actor, critics, optimisers,
                     learning-rate schedule, step()), built from the above.
  MaskedPPOLag /     PPOLag / CPPOPID with that model, plus: the entropy coefficient annealed
  MaskedCPPOPID      linearly over training, an optional critic warm-up (actor learning rate 0 for
                     the first epochs, so the advantages are not computed from untrained value heads
                     while the BC policy is updated), per-epoch training statistics, and greedy
                     validation every `eval_every` epochs keeping the best-AUC weights.

run() builds the OmniSafe configuration, trains one seed and returns the best network and the
per-epoch history.
"""

from __future__ import annotations

import copy
import os
import time
from collections import deque
from typing import Any, Callable

import numpy as np
import torch
import omnisafe.adapter.onpolicy_adapter as _onpolicy_adapter
import omnisafe.algorithms.on_policy.base.policy_gradient as _policy_gradient
from omnisafe.algorithms.on_policy.naive_lagrange.ppo_lag import PPOLag
from omnisafe.algorithms.on_policy.pid_lagrange.cppo_pid import CPPOPID
from omnisafe.utils.config import check_all_configs, get_default_kwargs_yaml
from omnisafe.utils.tools import recursive_check_config
from torch import nn
from rich.console import Console
from torch.distributions import Categorical

from budgetrag.controller import omnisafe_env
from budgetrag.controller.net import ControllerNet


class BatchLoader:
    """Drop-in for the DataLoader(TensorDataset, batch_size, shuffle) that OmniSafe's update uses: the same
    shuffled minibatches, indexed as whole tensors instead of one sample at a time (that took ~40% of an
    epoch here)."""

    def __init__(self, dataset, batch_size: int, shuffle: bool = True):
        self.tensors, self.batch_size, self.shuffle = dataset.tensors, int(batch_size), shuffle

    def __len__(self) -> int:
        return -(-len(self.tensors[0]) // self.batch_size)

    def __iter__(self):
        n = len(self.tensors[0])
        idx = torch.randperm(n) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            j = idx[i:i + self.batch_size]
            yield tuple(t[j] for t in self.tensors)


class MaskedActor(nn.Module):
    """OmniSafe actor interface (forward / predict / log_prob / std) over a masked ControllerNet."""

    def __init__(self, net: ControllerNet, feat_dim: int):
        super().__init__()
        self.net = net
        self.feat_dim = feat_dim
        self.std = 0.0                       # OmniSafe logs actor.std (Gaussian actors); not used here
        self._dist: Categorical | None = None

    def split(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return obs[..., :self.feat_dim], obs[..., self.feat_dim:] > 0.5

    def _distribution(self, obs: torch.Tensor) -> Categorical:
        x, m = self.split(obs)
        h = self.net.trunk(x)
        n = self.net
        return Categorical(logits=n.apply_mask(n.combine(n.stop(h), n.k(h), n.tier(h)), m))

    def forward(self, obs: torch.Tensor) -> Categorical:
        self._dist = self._distribution(obs)
        return self._dist

    def predict(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        self._dist = self._distribution(obs)
        a = self._dist.probs.argmax(-1) if deterministic else self._dist.sample()
        return nn.functional.one_hot(a, self._dist.probs.shape[-1]).float()

    def log_prob(self, act: torch.Tensor) -> torch.Tensor:
        assert self._dist is not None, "call forward or predict first"
        return self._dist.log_prob(act.argmax(-1))


class ValueCritic(nn.Module):
    """A V critic on the features part of the observation; returns [value] as OmniSafe's critics do."""

    def __init__(self, net: ControllerNet, feat_dim: int, which: str):
        super().__init__()
        self.net, self.feat_dim = net, feat_dim
        self.head = net.v_reward if which == "reward" else net.v_cost

    def forward(self, obs: torch.Tensor) -> list[torch.Tensor]:
        return [self.head(self.net.trunk(obs[..., :self.feat_dim])).squeeze(-1)]


class ActorLR:
    """Learning-rate schedule with OmniSafe's scheduler interface (step / get_last_lr):
    0 during the critic warm-up, then `lr` (constant) or decaying linearly to 0 by the last epoch."""

    def __init__(self, opt: torch.optim.Optimizer, lr: float, epochs: int, warmup: int = 0, decay: bool = False):
        self.opt, self.lr, self.epochs, self.warmup, self.decay = opt, lr, epochs, warmup, decay
        self.epoch = 0
        self._set()

    def _value(self) -> float:
        if self.epoch < self.warmup:
            return 0.0
        if not self.decay:
            return self.lr
        return self.lr * max(0.0, 1.0 - (self.epoch - self.warmup) / max(1, self.epochs - self.warmup))

    def _set(self) -> None:
        for g in self.opt.param_groups:
            g["lr"] = self._value()

    def step(self) -> None:
        self.epoch += 1
        self._set()

    def get_last_lr(self) -> list[float]:
        return [self._value()]


class MaskedActorCritic(nn.Module):
    def __init__(self, bc_state: dict, feat_dim: int, actor_lr: float, critic_lr: float, epochs: int,
                 warmup: int = 0, lr_decay: bool = False, train_trunk: bool = True):
        super().__init__()
        base = ControllerNet(obs_dim=feat_dim)
        base.load_state_dict(bc_state)
        self.actor = MaskedActor(copy.deepcopy(base), feat_dim)
        self.reward_critic = ValueCritic(copy.deepcopy(base), feat_dim, "reward")
        self.cost_critic = ValueCritic(copy.deepcopy(base), feat_dim, "cost")
        # policy heads of the critics' copies and value heads of the actor's copy get no gradient
        if not train_trunk:            # policy heads only: the BC trunk stays fixed in the actor
            self.actor.net.trunk.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam([q for q in self.actor.parameters() if q.requires_grad], lr=actor_lr)
        self.reward_critic_optimizer = torch.optim.Adam(self.reward_critic.parameters(), lr=critic_lr)
        self.cost_critic_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=critic_lr)
        self.actor_scheduler = ActorLR(self.actor_optimizer, actor_lr, epochs, warmup, lr_decay)

    def step(self, obs: torch.Tensor, deterministic: bool = False):
        with torch.no_grad():
            v_r = self.reward_critic(obs)
            v_c = self.cost_critic(obs)
            act = self.actor.predict(obs, deterministic=deterministic)
            logp = self.actor.log_prob(act)
        return act, v_r[0], v_c[0], logp

    forward = step


class MaskedMixin:
    """Overrides shared by MaskedPPOLag and MaskedCPPOPID. `setup` is set by run() before construction."""

    setup: dict[str, Any] = {}

    def _init_model(self) -> None:
        s = self.setup
        epochs = int(self._cfgs.train_cfgs.epochs)
        self._actor_critic = MaskedActorCritic(
            s["bc_state"], s["feat_dim"], float(self._cfgs.model_cfgs.actor.lr), float(self._cfgs.model_cfgs.critic.lr),
            epochs, int(s.get("critic_warmup", 0)), bool(s.get("lr_decay", False)),
            bool(s.get("train_trunk", True))).to(self._device)
        self._n_updates = 0
        self.history: list[dict] = []
        self.best = {"epoch": None, "auc": -np.inf, "state": None}

    def _init_log(self) -> None:
        super()._init_log()
        lg = self._logger
        if not self.setup.get("verbose", False):           # OmniSafe prints a table every epoch
            lg._console = Console(quiet=True)
        if "Train/PolicyStd" not in lg._current_row:      # registered only for Gaussian actors
            lg.register_key("Train/PolicyStd")
        w = int(self.setup.get("cost_window", 4096))      # Lagrange update uses the mean EpCost of this window
        for k in ("Metrics/EpRet", "Metrics/EpCost", "Metrics/EpLen"):
            lg._data[k] = deque(maxlen=w)
            lg._headers_windows[k] = w
        validate = self.setup.get("validate")
        if validate is not None:                           # the BC starting point, for reference (not selectable)
            ev = validate(self._actor_critic.actor.net)
            self.history.append({"epoch": 0, **ev})
            self.setup.get("log", print)(f"  epoch    0 (BC): val AUC {ev['auc']:.4f}")

    def _lambda(self) -> float:
        x = self._lagrange.lagrangian_multiplier
        return float(x.item() if isinstance(x, torch.Tensor) else x)

    def _update(self) -> None:
        s = self.setup
        epochs = int(self._cfgs.train_cfgs.epochs)
        e0, e1 = s.get("entropy", (0.0, 0.0))
        frac = self._n_updates / max(1, epochs - 1)
        self._cfgs.algo_cfgs.entropy_coef = float(e0 + (e1 - e0) * frac)
        t0 = time.time()
        super()._update()
        self._n_updates += 1
        ep = self._n_updates
        st = self._env._env.pop_stats()
        lg = self._logger
        row = {"epoch": ep, "train_f1": st["f1"], "train_spend": st["spend_frac"], "train_over": st["over"],
               "episodes": st["episodes"], "jc": lg.get_stats("Metrics/EpCost")[0], "lambda": self._lambda(),
               "entropy": lg.get_stats("Train/Entropy")[0], "entropy_coef": self._cfgs.algo_cfgs.entropy_coef,
               "actor_lr": self._actor_critic.actor_optimizer.param_groups[0]["lr"],
               "loss_vr": lg.get_stats("Loss/Loss_reward_critic")[0],
               "loss_vc": lg.get_stats("Loss/Loss_cost_critic")[0], "update_s": time.time() - t0}
        validate = s.get("validate")
        every = int(s.get("eval_every", 50))
        if validate is not None and (ep % every == 0 or ep == epochs):
            net = self._actor_critic.actor.net
            ev = validate(net)
            row.update(ev)
            if ev["auc"] > self.best["auc"] + 1e-12:
                self.best = {"epoch": ep, "auc": ev["auc"], "state": copy.deepcopy(net.state_dict())}
                if s.get("on_best") is not None:            # e.g. write the checkpoint now (survives a killed run)
                    s["on_best"](net, ep, ev)
            if s.get("on_eval") is not None:
                s["on_eval"](self.history + [row])
            s.get("log", print)(
                f"  epoch {ep:4d}: train F1 {row['train_f1']:.3f} spend {row['train_spend']:.3f} over "
                f"{row['train_over']:.4f} lambda {row['lambda']:.3f} entropy {row['entropy']:.3f} | "
                f"val AUC {ev['auc']:.4f}")
        self.history.append(row)


class MaskedPPOLag(MaskedMixin, PPOLag):
    pass


class MaskedCPPOPID(MaskedMixin, CPPOPID):
    pass


ALGOS = {"PPOLag": MaskedPPOLag, "CPPOPID": MaskedCPPOPID}


def make_cfgs(algo: str, seed: int, *, beta: float, actor_lr: float, critic_lr: float, num_envs: int,
              steps_per_epoch: int, epochs: int, update_iters: int, batch: int, clip: float, gamma: float,
              lam: float, max_grad_norm: float, threads: int, log_dir: str, extra: dict | None = None):
    cfgs = get_default_kwargs_yaml(algo, omnisafe_env.ENV_ID, "on-policy")
    custom = {
        "seed": int(seed),
        "train_cfgs": {"device": "cpu", "torch_threads": int(threads), "vector_env_nums": int(num_envs),
                       "parallel": 1, "total_steps": int(steps_per_epoch) * int(epochs)},
        "algo_cfgs": {"steps_per_epoch": int(steps_per_epoch), "update_iters": int(update_iters),
                      "batch_size": int(batch), "clip": float(clip), "gamma": float(gamma), "cost_gamma": float(gamma),
                      "lam": float(lam), "lam_c": float(lam), "obs_normalize": False, "reward_normalize": False,
                      "cost_normalize": False, "kl_early_stop": False, "use_critic_norm": False,
                      "max_grad_norm": float(max_grad_norm), "entropy_coef": 0.0},
        "logger_cfgs": {"use_wandb": False, "use_tensorboard": False, "log_dir": str(log_dir),
                        "save_model_freq": 10 ** 9},
        "model_cfgs": {"linear_lr_decay": False, "exploration_noise_anneal": False,
                       "actor": {"lr": float(actor_lr)}, "critic": {"lr": float(critic_lr)}},
        "lagrange_cfgs": {"cost_limit": float(beta)},
    }
    if extra:
        for k, v in extra.items():
            custom.setdefault(k, {}).update(v)
    recursive_check_config(custom, cfgs)
    cfgs.recurisve_update(custom)
    cfgs.recurisve_update({"exp_name": f"{algo}-{omnisafe_env.ENV_ID}", "env_id": omnisafe_env.ENV_ID, "algo": algo})
    cfgs.train_cfgs.recurisve_update({"epochs": int(epochs)})
    check_all_configs(cfgs, "on-policy")
    return cfgs


def run(arrays, mask, c_ref: float, bc_state: dict, seed: int, *, algo: str = "PPOLag", beta: float = 0.8,
        actor_lr: float = 1e-4, critic_lr: float = 3e-4, num_envs: int = 256, steps_per_epoch: int = 10240,
        epochs: int = 1200, update_iters: int = 4, batch: int = 512, clip: float = 0.2, gamma: float = 1.0,
        lam: float = 0.95, entropy=(0.01, 0.001), critic_warmup: int = 0, lr_decay: bool = False,
        max_grad_norm: float = 40.0, eval_every: int = 50, validate: Callable | None = None,
        train_range=(0.5, 12.0), threads: int = 4, log_dir: str = "runs", cost_window: int = 4096,
        lagrange: dict | None = None, train_trunk: bool = True, obs_noise: float = 0.0, log=print,
        verbose: bool = False, on_best: Callable | None = None, on_eval: Callable | None = None) -> tuple[ControllerNet, list[dict], dict]:
    """Train one seed. Returns (network with the best validation AUC (the last epoch's without
    validate), per-epoch history, {"best_epoch", "best_auc", "seconds"})."""
    omnisafe_env.configure(arrays, mask, c_ref, train_range, obs_noise)
    omnisafe_env.register()
    feat_dim = arrays.features.shape[-1] + 2 if arrays.features is not None else None
    if feat_dim is None:
        feat_dim = omnisafe_env.BudgetRAGCMDP(omnisafe_env.ENV_ID, num_envs=1).feat_dim
    cfgs = make_cfgs(algo, seed, beta=beta, actor_lr=actor_lr, critic_lr=critic_lr, num_envs=num_envs,
                     steps_per_epoch=steps_per_epoch, epochs=epochs, update_iters=update_iters, batch=batch,
                     clip=clip, gamma=gamma, lam=lam, max_grad_norm=max_grad_norm, threads=threads,
                     log_dir=log_dir, extra={"lagrange_cfgs": lagrange} if lagrange else None)
    torch.set_num_threads(int(threads))
    os.environ["OMNISAFE_DEVICE"] = "cpu"
    _policy_gradient.DataLoader = BatchLoader
    if not verbose:                                        # no rich progress bars for every rollout / update
        _onpolicy_adapter.track = _policy_gradient.track = lambda it, **kw: it
    cls = ALGOS[algo]
    cls.setup = {"bc_state": bc_state, "feat_dim": feat_dim, "entropy": tuple(entropy), "critic_warmup": critic_warmup,
                 "lr_decay": lr_decay, "eval_every": eval_every, "validate": validate, "cost_window": cost_window,
                 "log": log, "verbose": verbose, "train_trunk": train_trunk,
                 "on_best": on_best, "on_eval": on_eval}
    t0 = time.time()
    agent = cls(env_id=omnisafe_env.ENV_ID, cfgs=cfgs)
    agent.learn()
    net = agent._actor_critic.actor.net
    if agent.best["state"] is not None:
        net.load_state_dict(agent.best["state"])
    net.eval()
    return net, agent.history, {"best_epoch": agent.best["epoch"], "best_auc": agent.best["auc"],
                                "seconds": round(time.time() - t0, 1)}


__all__ = ["MaskedActor", "ValueCritic", "MaskedActorCritic", "MaskedPPOLag", "MaskedCPPOPID", "make_cfgs", "run"]
