# ====================================================================================================
# Stage 10: Behaviour cloning
# Source: src/budgetrag/controller/bc.py (reference copy; the code that runs is the original)
# Role in this stage: Behaviour cloning: set-valued oracle labels, the -log P(set) loss, training with early stopping.
# ====================================================================================================

"""Behaviour cloning (plan Stage 10): a warm-start policy that imitates the masked oracle.

Dataset. The Stage 7 oracle labels give, per training question and budget draw, the action
sequence of the best within-budget path that the mask allows (respect_mask=True). Each episode is
replayed in the simulator, which yields one (observation, mask, oracle action) tuple per step, so
the observations are exactly what the policy will see (84 features: 82 node features and the two
budget features at the budget left at that step).

Loss: cross-entropy of the masked policy (ControllerNet's log-probabilities after the mask) on the
oracle action. Training: Adam, gradient clipping, mini-batches; after every epoch the policy is run
greedily in the simulator on the validation split at each test budget, and the epoch with the best
AUC (budgetrag.eval.curves.auc) is kept.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from budgetrag.controller.net import ControllerNet
from budgetrag.env.arrays import CacheArrays
from budgetrag.env.mask import MaskTable
from budgetrag.env.oracle import oracle
from budgetrag.env.sim import VecBudgetRAGEnv, rollout
from budgetrag.eval.curves import auc


@dataclass
class BCData:
    obs: np.ndarray          # (M, F) float32
    mask: np.ndarray         # (M, A) bool
    action: np.ndarray       # (M,) int64
    episode: np.ndarray      # (M,) int64, index into the label rows
    step: np.ndarray         # (M,) int64, 0-based step within the episode
    target: np.ndarray | None = None   # (M, A) bool optimal-action sets (optimal_sets); None = one-hot action
    node: np.ndarray | None = None     # (M,) cache node of the state (optimal_sets)

    def __len__(self) -> int:
        return len(self.action)

    def concat(self, other: "BCData") -> "BCData":
        off = int(self.episode.max()) + 1 if len(self) else 0
        tg = None if self.target is None or other.target is None else np.concatenate([self.target, other.target])
        nd = None if self.node is None or other.node is None else np.concatenate([self.node, other.node])
        return BCData(obs=np.concatenate([self.obs, other.obs]), mask=np.concatenate([self.mask, other.mask]),
                      action=np.concatenate([self.action, other.action]),
                      episode=np.concatenate([self.episode, other.episode + off]),
                      step=np.concatenate([self.step, other.step]), target=tg, node=nd)


def replay(a: CacheArrays, mask: MaskTable, c_ref: float, qidx, budget, actions) -> BCData:
    """Run the given action sequences in the simulator; one tuple per step taken.
    Raises if a sequence takes a masked action or does not end with ANSWER."""
    qidx = np.asarray(qidx, dtype=np.int64)
    n = len(qidx)
    lens = np.array([len(x) for x in actions])
    width = int(lens.max())
    seq = np.full((n, width), -1, dtype=np.int64)
    for i, x in enumerate(actions):
        seq[i, :len(x)] = x
    env = VecBudgetRAGEnv(a, mask, c_ref, num_envs=n)
    obs, info = env.reset(options={"qidx": qidx, "budget": budget})
    parts = {k: [] for k in ("obs", "mask", "action", "episode", "step")}
    for s in range(width):
        live = ~env.done
        if not live.any():
            break
        if (seq[live, s] < 0).any():
            raise ValueError("an action sequence ended before its episode did")
        idx = np.flatnonzero(live)
        parts["obs"].append(obs[idx])
        parts["mask"].append(info["mask"][idx])
        parts["action"].append(seq[idx, s])
        parts["episode"].append(idx)
        parts["step"].append(np.full(len(idx), s))
        act = np.where(live, seq[:, s], 0)
        obs, _, _, _, info = env.step(act)
    if not env.all_done():
        raise ValueError("some action sequences did not end with ANSWER")
    return BCData(**{k: np.concatenate(v) for k, v in parts.items()})


def optimal_sets(a: CacheArrays, mask: MaskTable, c_ref: float, b0, tol: float = 1e-9,
                 skip_zero: bool = True) -> BCData:
    """Set-valued oracle labels for budgets b0 (Q,), one per question of `a`.

    The oracle's path is one of possibly many with the best within-budget F1 (it takes the
    cheapest, which depends on outcomes the policy cannot see: whether the small tier happens to
    be right). Here every path that the mask allows and that reaches the best F1 within B_0 counts:
    a state is any node on such a path, and its target is the set of actions that stay on one
    (RETRIEVE(K) if the child's subtree holds an optimal answer, ANSWER(t) if (node, t) is
    optimal). Questions where the best F1 is 0 (every action is equally good) give no tuples when
    skip_zero is set. `action` holds the cheapest-oracle action where the state is on that path,
    else -1; `target` is the (M, A) optimal-action set."""
    from budgetrag.env.oracle import path_feasible
    from budgetrag.features.build import budget_features
    Q, N, T = a.shape
    nK = len(a.k_choices)
    b0 = np.broadcast_to(np.asarray(b0, dtype=np.float64), (Q,)).copy()
    total = a.reach[:, :, None] + a.ans_cost
    valid = path_feasible(a, mask, b0) & (total <= b0[:, None, None] * (1 + tol))
    has = valid.reshape(Q, -1).any(1)
    best = np.where(valid, a.f1, -np.inf).reshape(Q, -1).max(1)
    opt = valid & (a.f1 >= best[:, None, None] - tol)
    keep = has & ((best > tol) if skip_zero else True)
    sub = opt.any(2)                                                   # subtree holds an optimal answer
    for n in range(N - 1, -1, -1):                                     # children have larger indices
        for j in range(nK):
            c = a.child[n, j]
            if c >= 0:
                sub[:, n] |= sub[:, c]
    tgt = np.zeros((Q, N, nK + T), dtype=bool)
    for j in range(nK):
        c = a.child[:, j]
        ok = c >= 0
        tgt[:, ok, j] = sub[:, c[ok]]
    tgt[:, :, nK:] = opt
    state = sub & keep[:, None]
    qi, ni = np.nonzero(state)
    left = b0[qi] - a.reach[qi, ni]
    md = min(a.max_depth, mask.max_depth)
    m = mask.allowed(a.depth[ni], left, md)
    if (tgt[qi, ni] & ~m).any():
        raise AssertionError("an optimal action is masked")
    if a.features is not None:
        obs = np.concatenate([a.features[qi, ni], budget_features(left, b0[qi], c_ref)], axis=1).astype(np.float32)
    else:
        raise ValueError("optimal_sets needs the Stage 8 features")
    # the cheapest-oracle action where the state is on the oracle's own path
    orc = oracle(a, b0, mask, respect_mask=True)
    act = np.full(len(qi), -1, dtype=np.int64)
    on = {}
    for q in np.flatnonzero(keep):
        n = 0
        for x in orc["actions"][q]:
            on[(q, n)] = x
            if x < nK:
                n = int(a.child[n, x])
    for i, (q, n) in enumerate(zip(qi, ni)):
        act[i] = on.get((int(q), int(n)), -1)
    return BCData(obs=obs, mask=m, action=act, episode=qi.astype(np.int64), step=a.depth[ni].astype(np.int64),
                  target=tgt[qi, ni], node=ni.astype(np.int64))


# ---- evaluation ------------------------------------------------------------------------------

def greedy_policy(net: ControllerNet, device="cpu"):
    def act(obs, mask, rng=None):
        with torch.no_grad():
            o = torch.as_tensor(obs, device=device)
            m = torch.as_tensor(mask, device=device)
            return net(o, m)[0].argmax(-1).cpu().numpy()
    return act


def evaluate(net: ControllerNet, a: CacheArrays, mask: MaskTable, c_ref: float, mults, device="cpu") -> dict:
    """Greedy episodes for every question at each test budget: F1, cost, over-budget share, AUC."""
    net.eval()
    Q = len(a.qids)
    mults = [float(m) for m in mults]
    q = np.tile(np.arange(Q), len(mults))
    b = np.repeat(np.asarray(mults) * c_ref, Q)
    r = rollout(a, mask, c_ref, greedy_policy(net, device), q, b)
    rows = []
    for j, m in enumerate(mults):
        s = slice(j * Q, (j + 1) * Q)
        acts = r["actions"][s]
        rows.append({"mult": m, "f1": float(r["f1"][s].mean()), "cost": float(r["cost"][s].mean() / c_ref),
                     "over": float(r["over"][s].mean()), "steps": float(r["steps"][s].mean()),
                     "depth": float(np.mean([len(x) - 1 for x in acts])),
                     "tiers": np.bincount(r["tier"][s], minlength=len(a.tiers)).tolist()})
    return {"budgets": rows, "auc": auc(mults, [x["f1"] for x in rows]),
            "over": float(r["over"].mean())}


def oracle_labels(a: CacheArrays, mask: MaskTable, c_ref: float, mults) -> dict:
    """Masked-oracle action sequences for every question at each budget multiple."""
    Q = len(a.qids)
    q, b, acts = [], [], []
    for m in mults:
        o = oracle(a, float(m) * c_ref, mask, respect_mask=True)
        q.append(np.arange(Q))
        b.append(np.full(Q, float(m) * c_ref))
        acts += o["actions"]
    return {"qidx": np.concatenate(q), "budget": np.concatenate(b), "actions": acts}


@torch.no_grad()
def action_accuracy(net: ControllerNet, data: BCData, device="cpu", batch: int = 65536) -> dict:
    """Share of oracle states where the greedy action equals the oracle's (teacher forcing),
    overall, at the first step and by the kind of oracle action."""
    net.eval()
    pred = []
    for i in range(0, len(data), batch):
        o = torch.as_tensor(data.obs[i:i + batch], device=device)
        m = torch.as_tensor(data.mask[i:i + batch], device=device)
        pred.append(net(o, m)[0].argmax(-1).cpu().numpy())
    pred = np.concatenate(pred)
    out = {}
    if data.target is not None:
        out["set_acc"] = float(data.target[np.arange(len(pred)), pred].mean())
    on = data.action >= 0                       # states on the cheapest oracle's path
    pred, act, step = pred[on], data.action[on], data.step[on]
    hit = pred == act
    nK = net.k.out_features
    is_ans = act >= nK
    out.update({"acc": float(hit.mean()), "acc_first": float(hit[step == 0].mean()),
                "acc_retrieve": float(hit[~is_ans].mean()) if (~is_ans).any() else float("nan"),
                "acc_answer": float(hit[is_ans].mean()) if is_ans.any() else float("nan"),
                "stop_acc": float(((pred >= nK) == is_ans).mean())})
    return out


# ---- training --------------------------------------------------------------------------------

def train(train: BCData, seed: int, *, lr: float = 3e-4, batch: int = 1024, epochs: int = 20, clip: float = 1.0,
          weight_decay: float = 0.0, dropout: float = 0.0, set_loss: str = "any", patience: int | None = None, validate=None, device="cpu", log=print,
          obs_dim: int | None = None, net_fn=None) -> tuple[ControllerNet, list[dict], int]:
    """validate(net) -> dict with "auc" (and anything else to log), run after every epoch; training stops
    early after `patience` epochs without a better validation AUC (None = run every epoch).
    net_fn(obs_dim, dropout) builds another network with ControllerNet's interface (Stage 14 variants).
    Returns (net with the best-AUC epoch's weights, per-epoch history, best epoch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    make = net_fn or (lambda d, p: ControllerNet(obs_dim=d, dropout=p))
    net = make(obs_dim or train.obs.shape[1], dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    X = torch.as_tensor(train.obs, device=device)
    M = torch.as_tensor(train.mask, device=device)
    Y = torch.as_tensor(train.action, device=device)
    S = None if train.target is None else torch.as_tensor(train.target, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    hist, best, best_auc, best_state = [], -1, -np.inf, None
    for ep in range(1, epochs + 1):
        net.train()
        t0 = time.time()
        perm = torch.randperm(len(Y), generator=g).to(device)
        tot, cor, n = 0.0, 0, 0
        for i in range(0, len(Y), batch):
            j = perm[i:i + batch]
            logp = net(X[j], M[j])[0]
            if S is None:              # one oracle action: cross-entropy
                loss = -logp.gather(1, Y[j, None]).squeeze(1).mean()
                ok = logp.argmax(-1) == Y[j]
            elif set_loss == "any":    # optimal-action set: -log P(set)
                loss = -torch.logsumexp(logp.masked_fill(~S[j], float("-inf")), -1).mean()
                ok = S[j].gather(1, logp.argmax(-1, keepdim=True)).squeeze(1)
            else:                      # "uniform": cross-entropy to the uniform distribution over the set
                p = S[j].float() / S[j].sum(1, keepdim=True)
                loss = -(p * logp.masked_fill(~S[j], 0.0)).sum(1).mean()
                ok = S[j].gather(1, logp.argmax(-1, keepdim=True)).squeeze(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            tot += float(loss) * len(j)
            cor += int(ok.sum())
            n += len(j)
        row = {"epoch": ep, "train_loss": tot / n, "train_acc": cor / n, "train_s": time.time() - t0}
        if validate is not None:
            row.update(validate(net))
            if row["auc"] > best_auc + 1e-12:
                best, best_auc, best_state = ep, row["auc"], copy.deepcopy(net.state_dict())
        hist.append(row)
        stop = validate is not None and patience is not None and ep - best >= patience
        log(f"  seed {seed} epoch {ep:2d}: loss {row['train_loss']:.4f} acc {row['train_acc']:.3f}"
            + (f" | val AUC {row['auc']:.4f} acc {row.get('val_acc', float('nan')):.3f}" if validate else ""))
        if stop:
            log(f"  seed {seed}: no better validation AUC for {patience} epochs, stopping after epoch {ep}")
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    else:
        best = epochs
    net.eval()
    return net, hist, best


__all__ = ["BCData", "replay", "optimal_sets", "greedy_policy", "evaluate", "oracle_labels", "action_accuracy", "train"]
