# ====================================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: src/budgetrag/env/sim.py (reference copy; the code that runs is the original)
# Role in this stage: Vectorised cache simulator (Gymnasium API): RETRIEVE(3/5) or ANSWER(S/M/L), reward = F1.
# ====================================================================================================

"""The cache simulator (plan Stage 7, steps 2 and 4).

An episode: a question and a budget B_0. The episode starts at the root, where the helper's
tentative answer (an observation feature) has already been paid for; that cost is charged with
the first step. RETRIEVE(K) moves to the child node and charges its step cost; ANSWER(t) charges
the tier's answer, ends the episode and gives reward = F1. At max_depth only ANSWER is allowed.
Every step returns info["cost"] (the cost signal a constrained-RL learner sees next to the reward)
and info["mask"] (the allowed actions at the next observation).

VecBudgetRAGEnv runs many episodes at once with NumPy. Two modes:
  sampling   reset() draws questions uniformly and B_0 ~ U[lo, hi] x c_ref; finished episodes
             restart automatically (gymnasium's autoreset convention: the returned observation
             is the new episode's, the finished episode's results are in info["final"]).
  fixed      reset(options={"qidx": ..., "budget": ...}) runs exactly those episodes once;
             finished slots stay done (used for evaluation and the oracle checks).

Observation. With Stage 8 features (arrays.features set): the node's 82 standardised features
followed by B_t / B_0 and log(B_0 / c_ref), 84 in all (budgetrag.features). Without them (tests,
Stage 7): depth one-hot (max_depth + 1), budget left, spent and B_0 in units of c_ref, the node's
tentative-answer mean log-prob and mean retrieval score.
"""

from __future__ import annotations

import gymnasium
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import batch_space

from budgetrag.env.arrays import CacheArrays
from budgetrag.env.mask import MaskTable
from budgetrag.features.build import budget_features


class VecBudgetRAGEnv(gymnasium.vector.VectorEnv):
    def __init__(self, arrays: CacheArrays, mask: MaskTable, c_ref: float, num_envs: int = 1024,
                 train_range=(0.5, 12.0), seed: int | None = None):
        self.a, self.m, self.c_ref = arrays, mask, float(c_ref)
        self.nK, self.T = len(arrays.k_choices), len(arrays.tiers)
        self.max_depth = min(arrays.max_depth, mask.max_depth)
        self.train_range = tuple(float(x) for x in train_range)
        if arrays.features is None:
            self.obs_dim = self.max_depth + 1 + 5
        else:
            self.obs_dim = arrays.features.shape[-1] + 2
        obs_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        # set the vector-env attributes directly: gymnasium < 1.0 takes them in VectorEnv.__init__,
        # gymnasium >= 1.0 takes no arguments and expects subclasses to set them
        act_space = spaces.Discrete(arrays.n_actions)
        self.num_envs = num_envs
        self.is_vector_env = True
        self.closed = False
        self.viewer = None               # gymnasium < 1.0 reads it in close()
        self.single_observation_space, self.single_action_space = obs_space, act_space
        self.observation_space = batch_space(obs_space, n=num_envs)
        self.action_space = batch_space(act_space, n=num_envs)
        self.rng = np.random.default_rng(seed)
        n = num_envs
        self.q = np.zeros(n, dtype=np.int64)
        self.node = np.zeros(n, dtype=np.int64)
        self.b0 = np.zeros(n)
        self.spent = np.zeros(n)
        self.pending = np.zeros(n)
        self.steps = np.zeros(n, dtype=np.int64)
        self.done = np.zeros(n, dtype=bool)
        self.fixed = False
        self.mask_now = np.zeros((n, arrays.n_actions), dtype=bool)
        self._ar = np.arange(n)

    # ---- episodes ------------------------------------------------------------------------
    def _start(self, idx, q, b0) -> None:
        self.q[idx], self.b0[idx] = q, b0
        self.node[idx] = 0
        self.spent[idx] = self.a.reach[q, 0]
        self.pending[idx] = self.a.reach[q, 0]
        self.steps[idx] = 0
        self.done[idx] = False

    def _sample(self, k: int):
        q = self.rng.integers(0, len(self.a.qids), k)
        lo, hi = self.train_range
        return q, self.rng.uniform(lo, hi, k) * self.c_ref

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "qidx" in options:
            q = np.asarray(options["qidx"], dtype=np.int64)
            b = np.broadcast_to(np.asarray(options["budget"], dtype=np.float64), q.shape)
            if len(q) != self.num_envs:
                raise ValueError(f"fixed mode needs {self.num_envs} episodes, got {len(q)}")
            self.fixed = True
            self._start(self._ar, q, b)
        else:
            self.fixed = False
            self._start(self._ar, *self._sample(self.num_envs))
        obs = self._obs()
        return obs, {"mask": self.mask_now.copy()}

    def _obs(self) -> np.ndarray:
        a, q, n = self.a, self.q, self.node
        left = self.b0 - self.spent
        d = a.depth[n]
        self.mask_now = self.m.allowed(d, left, self.max_depth)
        if a.features is not None:     # Stage 8 observation: 82 node features + B_t / B_0, log(B_0 / c_ref)
            o = np.empty((self.num_envs, self.obs_dim), dtype=np.float32)
            o[:, :-2] = a.features[q, n]
            o[:, -2:] = budget_features(left, self.b0, self.c_ref)
            return o
        o = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        o[self._ar, d] = 1.0
        j = self.max_depth + 1
        o[:, j] = left / self.c_ref
        o[:, j + 1] = self.spent / self.c_ref
        o[:, j + 2] = self.b0 / self.c_ref
        o[:, j + 3] = a.tent_logprob[q, n]
        o[:, j + 4] = a.score_mean[q, n]
        return o

    # ---- one step ------------------------------------------------------------------------
    def step(self, actions):
        act = np.asarray(actions, dtype=np.int64)
        live = ~self.done
        if not self.mask_now[self._ar[live], act[live]].all():
            bad = np.flatnonzero(live & ~self.mask_now[self._ar, act])
            raise ValueError(f"masked action taken in envs {bad[:10].tolist()}")
        a, q, n = self.a, self.q, self.node
        is_ret = act < self.nK
        child = a.child[n, np.where(is_ret, act, 0)]
        tier = np.clip(act - self.nK, 0, self.T - 1)
        cost = np.where(is_ret, a.step[q, np.maximum(child, 0)], a.ans_cost[q, n, tier])
        reward = np.where(is_ret, 0.0, a.f1[q, n, tier]).astype(np.float32)
        cost = np.where(live, cost, 0.0)
        reward = np.where(live, reward, 0.0).astype(np.float32)
        self.spent += cost                       # spent already holds the root's tentative answer
        cost = cost + np.where(live, self.pending, 0.0)   # ... which the cost signal charges with step 1
        self.pending[live] = 0.0
        self.node = np.where(live & is_ret, child, n)
        self.steps += live
        term = live & ~is_ret
        final = {"done": term.copy(), "f1": np.where(term, reward, np.nan), "cost": np.where(term, self.spent, np.nan),
                 "budget": self.b0.copy(), "qidx": self.q.copy(), "node": self.node.copy(),
                 "tier": np.where(term, tier, -1), "steps": self.steps.copy(),
                 "over": term & (self.spent > self.b0 * (1 + 1e-9))}
        self.done |= term
        if not self.fixed and term.any():
            idx = np.flatnonzero(term)
            self._start(idx, *self._sample(len(idx)))
        obs = self._obs()
        trunc = np.zeros(self.num_envs, dtype=bool)
        return obs, reward, term, trunc, {"cost": cost, "mask": self.mask_now.copy(), "final": final}

    def all_done(self) -> bool:
        return bool(self.done.all())


def rollout(arrays: CacheArrays, mask: MaskTable, c_ref: float, policy, qidx, budget, seed: int = 0) -> dict:
    """Run each (question, B_0) once with policy(obs, mask, rng) -> actions; per-episode results."""
    qidx = np.asarray(qidx, dtype=np.int64)
    env = VecBudgetRAGEnv(arrays, mask, c_ref, num_envs=len(qidx))
    obs, info = env.reset(options={"qidx": qidx, "budget": budget})
    if hasattr(policy, "bind"):          # rule-based baselines read the episode's question and node
        policy.bind(env)
    rng = np.random.default_rng(seed)
    n = len(qidx)
    out = {"f1": np.full(n, np.nan), "cost": np.full(n, np.nan), "node": np.zeros(n, dtype=int),
           "tier": np.full(n, -1), "steps": np.zeros(n, dtype=int), "over": np.zeros(n, dtype=bool),
           "actions": [[] for _ in range(n)], "step_cost": np.zeros(n)}
    for _ in range(env.max_depth + 1):
        if env.all_done():
            break
        live = ~env.done
        act = np.asarray(policy(obs, info["mask"], rng))
        obs, r, term, _, info = env.step(act)
        for i in np.flatnonzero(live):
            out["actions"][i].append(int(act[i]))
        f = info["final"]
        for k in ("f1", "cost", "node", "tier", "steps", "over"):
            out[k][f["done"]] = f[k][f["done"]]
    if not env.all_done():
        raise RuntimeError("episodes did not end within max_depth + 1 steps")
    out["budget"] = np.broadcast_to(np.asarray(budget, dtype=np.float64), qidx.shape).copy()
    out["qidx"] = qidx
    return out


class BudgetRAGEnv(gymnasium.Env):
    """One episode at a time (the gymnasium.Env the plan names); wraps the vector env."""

    metadata = {"render_modes": []}

    def __init__(self, arrays: CacheArrays, mask: MaskTable, c_ref: float, train_range=(0.5, 12.0),
                 budget: float | None = None):
        self.v = VecBudgetRAGEnv(arrays, mask, c_ref, num_envs=1, train_range=train_range)
        self.observation_space = self.v.single_observation_space
        self.action_space = self.v.single_action_space
        self.budget = budget            # fixed B_0 (USD) for evaluation runs; None = sample

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.v.rng = np.random.default_rng(seed)
        opts = dict(options or {})
        if "qidx" in opts or self.budget is not None:
            q = opts.get("qidx", self.v.rng.integers(0, len(self.v.a.qids)))
            b = opts.get("budget", self.budget)
            if b is None:
                b = self.v.rng.uniform(*self.v.train_range) * self.v.c_ref
            obs, info = self.v.reset(options={"qidx": [int(q)], "budget": [float(b)]})
        else:
            obs, info = self.v.reset()
            self.v.fixed = True          # one episode per reset
        return obs[0], {"mask": info["mask"][0]}

    def step(self, action):
        obs, r, term, trunc, info = self.v.step(np.array([int(action)]))
        f = info["final"]
        out = {"cost": float(info["cost"][0]), "mask": info["mask"][0]}
        if term[0]:
            out.update(episode_f1=float(f["f1"][0]), episode_cost=float(f["cost"][0]), over_budget=bool(f["over"][0]))
        return obs[0], float(r[0]), bool(term[0]), bool(trunc[0]), out

    def action_masks(self) -> np.ndarray:
        return self.v.mask_now[0].copy()


__all__ = ["VecBudgetRAGEnv", "BudgetRAGEnv", "rollout"]
