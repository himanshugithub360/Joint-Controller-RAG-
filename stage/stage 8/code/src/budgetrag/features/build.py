# ====================================================================================================
# Stage 8: Features and the complexity classifier
# Source: src/budgetrag/features/build.py (reference copy; the code that runs is the original)
# Role in this stage: The 82 budget-free observation features of one tree node (query, complexity, evidence, confidence, progress).
# ====================================================================================================

"""Observation features of one tree node (plan Stage 8).

84 dimensions = 82 budget-free ones, computed here once per (question, node) and stored in the
cache, plus 2 budget ones the environment appends at run time:

  query       64  PCA of the E5 question embedding (fitted on the train pool)
  complexity   4  Adaptive-RAG classifier P(no retrieval), P(single-step), P(multi-step); E5 tokens / 64
  evidence     6  this step's top-1 score, mean score of the K passages it added, top-1 minus the K-th,
                  share of the step's top-K hits already in the parent's evidence, passages added / 5,
                  total passages / 15 (all 0 at the root)
  confidence   3  tentative answer mean token log-prob; 1 if its normalised text differs from the
                  parent's (0 at the root); 1 if it appears (normalised, whole words) in a passage
  progress     5  one-hot depth 0..3; helper input tokens so far / 4,096
  budget       2  B_t / B_0, log(B_0 / c_ref)                                  (added by the env)

One path builds the features for both the cache and live runs: each side turns its records into
the same NodeRecord list (root .. node) and calls node_features(). Raw values are stored; the
Scaler standardises them with train-pool means and standard deviations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from budgetrag.eval.metrics import normalize_answer

PCA_DIM = 64
MAX_DEPTH = 3
QUERY = [f"q_pca_{i:02d}" for i in range(PCA_DIM)]
COMPLEXITY = ["p_no_retrieval", "p_single_step", "p_multi_step", "question_len"]
EVIDENCE = ["top1_score", "mean_topk_score", "top1_minus_topk", "overlap_prev", "new_passages", "total_passages"]
CONFIDENCE = ["tent_logprob", "tent_changed", "tent_in_evidence"]
PROGRESS = [f"depth_{d}" for d in range(MAX_DEPTH + 1)] + ["input_tokens"]
BUDGET = ["budget_left", "log_b0_over_cref"]
NAMES = QUERY + COMPLEXITY + EVIDENCE + CONFIDENCE + PROGRESS      # 82, stored in the cache
ALL_NAMES = NAMES + BUDGET                                          # 84, the observation
N_STATIC = len(NAMES)
GROUPS = {"query": QUERY, "complexity": COMPLEXITY, "evidence": EVIDENCE, "confidence": CONFIDENCE,
          "progress": PROGRESS, "budget": BUDGET}

# One-hot and 0/1 features are left as they are by the scaler.
BINARY = set(PROGRESS[:-1]) | {"tent_changed", "tent_in_evidence"}


@dataclass(frozen=True)
class Scales:
    qlen: float = 64.0
    tokens: float = 4096.0
    passages: float = 15.0
    max_k: float = 5.0


@dataclass
class QuestionRecord:
    """Per-question inputs: PCA'd E5 embedding, classifier probabilities, E5 token count."""
    qpca: np.ndarray            # (64,)
    probs: np.ndarray           # (3,) no retrieval, single-step, multi-step
    n_tokens: int


@dataclass
class NodeRecord:
    """What the runner knows about one node it has reached.

    doc_ids / doc_scores: the node's evidence (parent's evidence + passages this step added), each
    passage with the score it got from the query that retrieved it. hits: the raw top-10 doc ids of
    that query (empty at the root). tentative: the helper's extracted tentative answer at this node.
    helper_in: helper input tokens spent at this node so far: its tentative-answer prompt, plus the
    sub-query prompt if it continues (only counted from the child on, see node_features)."""
    depth: int
    k: int                      # K of the RETRIEVE that reached the node (0 at the root)
    doc_ids: Sequence[int]
    doc_scores: Sequence[float]
    hits: Sequence[int]
    tentative: str
    tent_logprob: float
    n_in_tentative: int
    n_in_subquery: int = 0      # 0 if the node has not written a sub-query (yet)


def _contains(passage_norm: str, ans_norm: str) -> bool:
    return f" {ans_norm} " in f" {passage_norm} "


def node_features(q: QuestionRecord, chain: Sequence[NodeRecord], passage_norm: Callable[[int], str],
                  scales: Scales = Scales()) -> np.ndarray:
    """82 raw features of chain[-1]; chain runs root .. node. passage_norm(doc_id) returns the passage's
    'title text' after normalize_answer (callers cache it)."""
    node = chain[-1]
    parent = chain[-2] if len(chain) > 1 else None
    f = np.zeros(N_STATIC, dtype=np.float64)
    f[:PCA_DIM] = q.qpca
    i = PCA_DIM
    f[i:i + 3] = q.probs
    f[i + 3] = q.n_tokens / scales.qlen
    i += 4
    if parent is not None:
        n_par = len(parent.doc_ids)
        added = np.asarray(node.doc_scores[n_par:], dtype=np.float64)
        if len(added):
            f[i] = added[0]
            f[i + 1] = added.mean()
            f[i + 2] = added[0] - added[-1]
        seen = set(int(d) for d in parent.doc_ids)
        top = [int(d) for d in node.hits[:node.k]]
        f[i + 3] = sum(d in seen for d in top) / node.k if node.k else 0.0
        f[i + 4] = len(added) / scales.max_k
    f[i + 5] = len(node.doc_ids) / scales.passages
    i += 6
    ans = normalize_answer(node.tentative or "")
    f[i] = node.tent_logprob
    if parent is not None:
        f[i + 1] = float(ans != normalize_answer(parent.tentative or ""))
    if ans and node.doc_ids:
        f[i + 2] = float(any(_contains(passage_norm(int(d)), ans) for d in node.doc_ids))
    i += 3
    f[i + min(node.depth, MAX_DEPTH)] = 1.0
    # every tentative prompt on the path, and the sub-queries that led down it (ancestors with depth >= 1)
    toks = sum(n.n_in_tentative for n in chain) + sum(n.n_in_subquery for n in chain[:-1])
    f[i + MAX_DEPTH + 1] = toks / scales.tokens
    return f.astype(np.float32)


def budget_features(budget_left: np.ndarray, b0: np.ndarray, c_ref: float) -> np.ndarray:
    """The 2 run-time features: B_t / B_0 and log(B_0 / c_ref), shape (..., 2)."""
    b0 = np.asarray(b0, dtype=np.float64)
    return np.stack([np.asarray(budget_left) / b0, np.log(b0 / c_ref)], axis=-1).astype(np.float32)


class PCA:
    """PCA fitted with an SVD of the centred train-pool embeddings."""

    def __init__(self, mean: np.ndarray, components: np.ndarray, explained: np.ndarray | None = None):
        self.mean, self.components, self.explained = mean, components, explained

    @classmethod
    def fit(cls, x: np.ndarray, dim: int = PCA_DIM) -> "PCA":
        x = np.asarray(x, dtype=np.float64)
        mu = x.mean(0)
        _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
        var = s ** 2
        return cls(mu, vt[:dim], var[:dim] / var.sum())

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float64) - self.mean) @ self.components.T).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, components=self.components, explained=self.explained)

    @classmethod
    def load(cls, path: Path) -> "PCA":
        z = np.load(path)
        return cls(z["mean"], z["components"], z["explained"])


class Scaler:
    """Standardise with train-pool mean and std; binary and one-hot features stay unchanged."""

    def __init__(self, names: list[str], mean: np.ndarray, std: np.ndarray):
        self.names, self.mean, self.std = list(names), np.asarray(mean, np.float64), np.asarray(std, np.float64)

    @classmethod
    def fit(cls, x: np.ndarray, names: list[str] = NAMES) -> "Scaler":
        x = np.asarray(x, dtype=np.float64).reshape(-1, len(names))
        mean, std = x.mean(0), x.std(0)
        for j, n in enumerate(names):
            if n in BINARY or std[j] < 1e-8:
                mean[j], std[j] = 0.0, 1.0
        return cls(names, mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"names": self.names, "mean": self.mean.tolist(), "std": self.std.tolist()},
                                   indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Scaler":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d["names"], np.array(d["mean"]), np.array(d["std"]))


__all__ = ["NAMES", "ALL_NAMES", "N_STATIC", "GROUPS", "BINARY", "Scales", "QuestionRecord", "NodeRecord",
           "node_features", "budget_features", "PCA", "Scaler"]
