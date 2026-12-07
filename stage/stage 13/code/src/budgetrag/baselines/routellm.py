# ====================================================================================================
# Stage 13: Baselines
# Source: src/budgetrag/baselines/routellm.py (reference copy; the code that runs is the original)
# Role in this stage: B6: RouteLLM's matrix-factorisation router, trained with its own code on our tier labels.
# ====================================================================================================

"""B6: RouteLLM's matrix-factorisation (mf) router, trained with its own code on our tier labels.

Labels (plan Stage 13, step 2): for each training question at the fixed node, the preferred tier
is the cheapest one reaching the best F1 there. RouteLLM trains on pairwise battles
({model_a, model_b, winner, idx}), so each question gives one battle per other tier, won by the
preferred tier.

RouteLLM's code (third_party/RouteLLM, pinned) is imported, not edited:
  - train_matrix_factorization.MFModel_Train / PairwiseDataset / train_loops with the script's
    own settings (dim 128, batch 64, 100 epochs, alpha 0.1, lr 3e-4, weight decay 1e-5,
    95/5 shuffle split, seed 42).
  - Prompt embeddings: RouteLLM calls OpenAI's text-embedding-3-small; here the prompts are the
    questions' E5-base-v2 embeddings (Stage 8, 768-d), so no API is called. The module imports
    `openai` at load time only to build a client; a stub stands in for it.
  - Our three tiers are added to its MODEL_IDS table at run time (the dict it reads).
Scoring follows its MFModel.forward: s_t = w . (normalize(P_t) * proj(e_q)), and the win rate of
tier a over b is sigmoid(s_a - s_b). RouteLLM routes between two models with a threshold on the
strong model's win rate; with three tiers the router climbs S -> M -> L while the next tier's win
rate over the current one is at least alpha.
"""

from __future__ import annotations

import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch


def _import_mf(third_party: Path):
    stubbed = "openai" not in sys.modules
    if stubbed:
        stub = types.ModuleType("openai")
        stub.OpenAI = lambda *a, **k: None          # the embedding client is built but never called
        sys.modules["openai"] = stub
    p = str(third_party / "RouteLLM")
    if p not in sys.path:
        sys.path.insert(0, p)
    try:
        from routellm.routers.matrix_factorization import train_matrix_factorization as tm
    finally:
        if stubbed:                                 # other libraries probe for a real openai package
            sys.modules.pop("openai", None)
    return tm


def tier_names(tiers) -> list[str]:
    return [f"budgetrag-tier-{t}" for t in tiers]


def battles(f1: np.ndarray, tiers, tol: float = 1e-9) -> list[dict]:
    """f1 (Q, T) at the fixed node -> RouteLLM pairwise records (idx = question row)."""
    names = tier_names(tiers)
    best = f1.max(1)
    pref = np.argmax(f1 >= best[:, None] - tol, axis=1)          # cheapest tier reaching the best F1
    out = []
    for i, p in enumerate(pref):
        for t in range(f1.shape[1]):
            if t != p:
                out.append({"idx": int(i), "model_a": names[p], "model_b": names[t], "winner": "model_a"})
    return out


def train(emb: np.ndarray, records: list[dict], tiers, third_party: Path, work: Path, log=print) -> dict:
    """Train the mf router exactly as train_matrix_factorization.__main__ does (CPU)."""
    tm = _import_mf(third_party)
    for n in tier_names(tiers):
        tm.MODEL_IDS.setdefault(n, len(tm.MODEL_IDS))
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    work.mkdir(parents=True, exist_ok=True)
    npy = work / "prompt_embeddings.npy"
    np.save(npy, emb.astype(np.float32))
    dim, batch_size, num_epochs, alpha, use_proj, lr, wd = 128, 64, 100, 0.1, True, 3e-4, 1e-5
    data = [s for s in records if s["winner"] in ["model_a", "model_b"] and s["model_a"] != s["model_b"]]
    sh = data.copy()
    random.shuffle(sh)
    tr, te = sh[: int(len(sh) * 0.95)], sh[int(len(sh) * 0.95):]
    net = tm.MFModel_Train(dim=dim, num_models=len(tm.MODEL_IDS), num_prompts=len(emb), text_dim=emb.shape[1],
                           use_proj=use_proj, npy_path=str(npy))
    tm.train_loops(net, tm.PairwiseDataset(tr).get_dataloaders(batch_size=batch_size, shuffle=True),
                   tm.PairwiseDataset(te).get_dataloaders(1024, shuffle=False), lr=lr, weight_decay=wd, alpha=alpha,
                   num_epochs=num_epochs, device="cpu")
    loss, acc = tm.evaluator(net, tm.PairwiseDataset(te).get_dataloaders(1024, shuffle=False), "cpu")
    ids = [tm.MODEL_IDS[n] for n in tier_names(tiers)]
    state = {k: v.cpu() for k, v in net.state_dict().items() if k != "Q.weight"}   # as RouteLLM: drop Q
    ck = {"state_dict": state, "model_ids": ids, "tiers": list(tiers), "dim": dim, "text_dim": int(emb.shape[1]),
          "use_proj": use_proj, "battles": len(data), "train": len(tr), "held_out": len(te),
          "held_out_loss": loss, "held_out_acc": acc,
          "settings": {"batch_size": batch_size, "num_epochs": num_epochs, "alpha": alpha, "lr": lr, "weight_decay": wd}}
    log(f"RouteLLM mf: {len(data)} battles, held-out accuracy {acc:.3f}")
    return ck


def scores(ck: dict, emb: np.ndarray) -> np.ndarray:
    """(Q, T) router scores s_t, MFModel.forward's formula with the trained weights."""
    sd = ck["state_dict"]
    P = sd["P.weight"][ck["model_ids"]]
    P = torch.nn.functional.normalize(P, p=2, dim=1)
    e = torch.as_tensor(emb, dtype=torch.float32)
    proj = e @ sd["text_proj.weight"].T if ck["use_proj"] else e
    w = sd["classifier.weight"][0]
    return ((proj[:, None, :] * P[None]) @ w).numpy()


def route(s: np.ndarray, alpha: float) -> np.ndarray:
    """Climb S -> M -> L while sigmoid(s_next - s_cur) >= alpha."""
    Q, T = s.shape
    t = np.zeros(Q, dtype=np.int64)
    up = np.ones(Q, dtype=bool)
    for j in range(1, T):
        wr = 1 / (1 + np.exp(-(s[:, j] - s[:, j - 1])))
        up &= wr >= alpha
        t[up] = j
    return t


__all__ = ["battles", "train", "scores", "route", "tier_names"]
