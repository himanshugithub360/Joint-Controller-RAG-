# =================================================================================================
# Stage 14: Evaluation runs and experiments
# Source: src/budgetrag/controller/variants.py (reference copy; the code that runs is the original)
# Role in this stage: E4 variants: separate trunks, dropped input groups, no action mask.
# =================================================================================================

"""Controller variants for the Stage 14 experiments (E2 fixed-budget policies, E4 ablations).

Every variant keeps the interface of ControllerNet (forward(obs, mask) -> (log-probs, V_r, V_c)), so
behaviour cloning (controller.bc.train with net_fn), greedy evaluation (controller.bc.evaluate) and
the simulator's rollout use it unchanged.

  SeparateTrunkNet   E4 "no shared trunk": the stop, K and tier heads each get their own
                     84 -> 256 -> 256 trunk (the value heads sit on the stop trunk).
  DropNet            E4 "no budget input" and "no <feature group>": the given observation columns
                     are set to 0 before the network sees them, in training and at run time. The
                     node features are standardised (train-pool mean 0), so 0 is the mean value and
                     the input carries no information about the episode.
  no_mask_table      E4 "no mask": a MaskTable whose cost estimates are -inf, so every action is
                     allowed (except RETRIEVE at the deepest level); the policy must keep within
                     B_0 from the budget features alone and an episode can overspend.

load_variant(checkpoint) rebuilds any of these from a Stage 14 checkpoint dict.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from budgetrag.controller.net import N_K, N_TIERS, ControllerNet, _init
from budgetrag.env.mask import MaskTable


class SeparateTrunkNet(nn.Module):
    """Three independent trunks (stop, K, tier) instead of one shared trunk."""

    def __init__(self, obs_dim: int = 84, hidden: int = 256, head_gain: float = 0.01, dropout: float = 0.0):
        super().__init__()
        g = nn.init.calculate_gain("relu")

        def trunk():
            return nn.Sequential(_init(nn.Linear(obs_dim, hidden), g), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
                                 _init(nn.Linear(hidden, hidden), g), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.t_stop, self.t_k, self.t_tier = trunk(), trunk(), trunk()
        self.stop = _init(nn.Linear(hidden, 2), head_gain)
        self.k = _init(nn.Linear(hidden, N_K), head_gain)
        self.tier = _init(nn.Linear(hidden, N_TIERS), head_gain)
        self.v_reward = _init(nn.Linear(hidden, 1), 1.0)
        self.v_cost = _init(nn.Linear(hidden, 1), 1.0)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None):
        hs = self.t_stop(obs)
        logp = ControllerNet.apply_mask(ControllerNet.combine(self.stop(hs), self.k(self.t_k(obs)),
                                                              self.tier(self.t_tier(obs))), mask)
        return logp, self.v_reward(hs).squeeze(-1), self.v_cost(hs).squeeze(-1)


class DropNet(nn.Module):
    """Wraps a network; the observation columns `cols` are zeroed before it."""

    def __init__(self, net: nn.Module, cols, obs_dim: int):
        super().__init__()
        self.net = net
        keep = torch.ones(obs_dim)
        keep[list(cols)] = 0.0
        self.register_buffer("keep", keep)

    @property
    def k(self) -> nn.Module:               # action_accuracy reads net.k.out_features
        return self.net.k

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None):
        return self.net(obs * self.keep, mask)


def no_mask_table(base: MaskTable) -> MaskTable:
    return MaskTable(ret=np.full_like(base.ret, -np.inf), ans=np.full_like(base.ans, -np.inf),
                     k_choices=base.k_choices, tiers=base.tiers, view=base.view, source="no mask (all allowed)")


def obs_columns(feature_names: list[str]) -> dict[str, list[int]]:
    """Observation column indices per group: the 82 node features in `feature_names` order, then the 2
    budget features (budgetrag.features.build.GROUPS)."""
    from budgetrag.features.build import GROUPS
    idx = {n: i for i, n in enumerate(list(feature_names) + GROUPS["budget"])}
    return {g: [idx[n] for n in names] for g, names in GROUPS.items()}


def make_net(kind: str, obs_dim: int, drop_cols=(), dropout: float = 0.0) -> nn.Module:
    base = SeparateTrunkNet(obs_dim, dropout=dropout) if kind == "separate" else ControllerNet(obs_dim, dropout=dropout)
    return DropNet(base, drop_cols, obs_dim) if len(drop_cols) else base


def load_variant(ck: dict) -> nn.Module:
    """A Stage 10-14 checkpoint dict -> the network in eval mode (Stage 10/12 checkpoints have no "net")."""
    net = make_net(ck.get("net", "shared"), int(ck["obs_dim"]), ck.get("drop_cols", ()))
    net.load_state_dict(ck["state_dict"])
    return net.eval()


__all__ = ["SeparateTrunkNet", "DropNet", "no_mask_table", "obs_columns", "make_net", "load_variant"]
