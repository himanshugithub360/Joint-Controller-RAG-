# ====================================================================================================
# Stage 9: Controller network and action masking
# Source: src/budgetrag/controller/net.py (reference copy; the code that runs is the original)
# Role in this stage: Controller network: 84 features -> trunk -> stop / K / tier heads -> masked 5-way distribution + value heads.
# ====================================================================================================

"""Controller network (plan Stage 9): 84 observation features -> masked distribution over 5 actions,
plus reward and cost value heads.

Trunk: Linear(84, 256) -> LayerNorm -> ReLU -> Linear(256, 256) -> LayerNorm -> ReLU.
Heads on the trunk: stop (retrieve, answer), K (3, 5), tier (S, M, L), reward value, cost value.
The 5 action log-probabilities, in the simulator's action order
[RETRIEVE(3), RETRIEVE(5), ANSWER(S), ANSWER(M), ANSWER(L)], combine the factored heads:
    log P(RETRIEVE(K)) = log P(retrieve) + log P(K),   log P(ANSWER(t)) = log P(answer) + log P(t).
The mask is applied after combining (disallowed -> -inf, then log-softmax over the 5), so the
distribution stays valid when a whole branch is masked (e.g. RETRIEVE at the deepest level).
Heads start with orthogonal weights of gain 0.01, so the first policy is close to uniform over the
allowed actions (each branch ~1/2, each K ~1/2, each tier ~1/3).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

OBS_DIM = 84
N_K, N_TIERS = 2, 3
N_ACTIONS = N_K + N_TIERS
NEG_INF = float("-inf")


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class ControllerNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256, head_gain: float = 0.01, dropout: float = 0.0):
        super().__init__()
        g = nn.init.calculate_gain("relu")
        # dropout (behaviour cloning only, Stage 10) is a no-op in eval mode and adds no parameters
        self.trunk = nn.Sequential(
            _init(nn.Linear(obs_dim, hidden), g), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
            _init(nn.Linear(hidden, hidden), g), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.stop = _init(nn.Linear(hidden, 2), head_gain)        # 0 retrieve, 1 answer
        self.k = _init(nn.Linear(hidden, N_K), head_gain)
        self.tier = _init(nn.Linear(hidden, N_TIERS), head_gain)
        self.v_reward = _init(nn.Linear(hidden, 1), 1.0)
        self.v_cost = _init(nn.Linear(hidden, 1), 1.0)

    @staticmethod
    def combine(stop: torch.Tensor, k: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        """Factored head logits -> 5 joint log-probabilities (before masking)."""
        ls, lk, lt = stop.log_softmax(-1), k.log_softmax(-1), tier.log_softmax(-1)
        return torch.cat([ls[..., :1] + lk, ls[..., 1:] + lt], dim=-1)

    @staticmethod
    def apply_mask(logp: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Disallowed actions -> -inf, renormalise over the 5. Every row needs an allowed action."""
        if mask is None:
            return logp
        return logp.masked_fill(~mask.bool(), NEG_INF).log_softmax(-1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None):
        """Returns (masked action log-probs (B, 5), reward value (B,), cost value (B,))."""
        h = self.trunk(obs)
        logp = self.apply_mask(self.combine(self.stop(h), self.k(h), self.tier(h)), mask)
        return logp, self.v_reward(h).squeeze(-1), self.v_cost(h).squeeze(-1)

    def dist(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> Categorical:
        return Categorical(logits=self.forward(obs, mask)[0])

    @torch.no_grad()
    def act(self, obs: torch.Tensor, mask: torch.Tensor | None = None, deterministic: bool = False) -> torch.Tensor:
        logp = self.forward(obs, mask)[0]
        return logp.argmax(-1) if deterministic else Categorical(logits=logp).sample()


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


__all__ = ["OBS_DIM", "N_ACTIONS", "ControllerNet", "n_params"]
