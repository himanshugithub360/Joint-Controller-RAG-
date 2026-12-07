# ============================================================================================
# Stage 8: Features and the complexity classifier
# Source: tests/test_features.py (reference copy; the code that runs is the original)
# Role in this stage: 84 dimensions, no NaN, features from cache equal features computed live.
# ============================================================================================

"""Stage 8: observation features (plan Stage 8, unit tests)."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from budgetrag.config import load_config, repo_path
from budgetrag.features import (ALL_NAMES, NAMES, PCA, NodeRecord, QuestionRecord, Scaler, Scales, budget_features,
                                node_features)

TEXT = {1: "paris is the capital of france", 2: "berlin is in germany", 3: "rome italy", 4: "madrid spain",
        5: "lisbon portugal", 6: "vienna austria", 7: "athens greece"}


def q_rec():
    return QuestionRecord(qpca=np.arange(64, dtype=np.float32) / 64, probs=np.array([0.2, 0.5, 0.3]), n_tokens=12)


def chain():
    root = NodeRecord(depth=0, k=0, doc_ids=[], doc_scores=[], hits=[], tentative="Berlin", tent_logprob=-0.9,
                      n_in_tentative=100)
    d1 = NodeRecord(depth=1, k=3, doc_ids=[1, 2, 3], doc_scores=[0.9, 0.8, 0.7], hits=[1, 2, 3, 4, 5],
                    tentative="Paris", tent_logprob=-0.2, n_in_tentative=400, n_in_subquery=380)
    # sub-query hits 2 and 1 again (already in the evidence), then 4, 5, 6 are new
    d2 = NodeRecord(depth=2, k=3, doc_ids=[1, 2, 3, 4, 5, 6], doc_scores=[0.9, 0.8, 0.7, 0.85, 0.83, 0.80],
                    hits=[2, 1, 4, 5, 6], tentative="the Paris", tent_logprob=-0.1, n_in_tentative=700)
    return [root, d1, d2]


def feats(n):
    return dict(zip(NAMES, node_features(q_rec(), chain()[:n + 1], lambda d: TEXT[d], Scales())))


def test_dimensions():
    assert len(NAMES) == 82 and len(ALL_NAMES) == 84 and len(set(ALL_NAMES)) == 84
    assert node_features(q_rec(), chain(), lambda d: TEXT[d]).shape == (82,)
    assert budget_features(np.array([1.0, 0.5]), np.array([2.0, 2.0]), 1.0).shape == (2, 2)


def test_root():
    f = feats(0)
    assert f["depth_0"] == 1 and f["depth_1"] == 0
    assert all(f[n] == 0 for n in ["top1_score", "mean_topk_score", "overlap_prev", "new_passages", "total_passages",
                                   "tent_changed", "tent_in_evidence"])
    assert f["input_tokens"] == pytest.approx(100 / 4096)
    assert f["question_len"] == pytest.approx(12 / 64) and f["p_single_step"] == pytest.approx(0.5)


def test_evidence_and_confidence():
    f = feats(1)
    assert f["top1_score"] == pytest.approx(0.9) and f["mean_topk_score"] == pytest.approx(0.8)
    assert f["top1_minus_topk"] == pytest.approx(0.2)
    assert f["overlap_prev"] == 0 and f["new_passages"] == pytest.approx(3 / 5)
    assert f["total_passages"] == pytest.approx(3 / 15)
    assert f["tent_changed"] == 1 and f["tent_in_evidence"] == 1        # "paris" is in passage 1
    assert f["input_tokens"] == pytest.approx((100 + 400) / 4096)
    f = feats(2)
    assert f["top1_score"] == pytest.approx(0.85) and f["top1_minus_topk"] == pytest.approx(0.05)
    assert f["overlap_prev"] == pytest.approx(2 / 3)                     # top-3 hits 2, 1, 4: two already seen
    assert f["tent_changed"] == 0                                        # "the Paris" normalises to "paris"
    assert f["input_tokens"] == pytest.approx((100 + 400 + 700 + 380) / 4096)   # d1's sub-query counted at d2
    assert f["depth_2"] == 1


def test_whole_words_only():
    c = chain()[:2]
    c[1].tentative = "par"
    assert dict(zip(NAMES, node_features(q_rec(), c, lambda d: TEXT[d])))["tent_in_evidence"] == 0


def test_budget_features():
    b = budget_features(np.array([3.0]), np.array([4.0]), 2.0)[0]
    assert b[0] == pytest.approx(0.75) and b[1] == pytest.approx(np.log(2.0))


def test_pca_and_scaler(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 20)) @ rng.normal(size=(20, 20))
    p = PCA.fit(x, 5)
    z = p.transform(x)
    assert z.shape == (300, 5) and np.allclose(z.mean(0), 0, atol=1e-5)
    assert np.all(np.diff(z.var(0)) <= 1e-6)                    # components by decreasing variance
    p.save(tmp_path / "p.npz")
    assert np.allclose(PCA.load(tmp_path / "p.npz").transform(x), z)
    X = rng.normal(3, 2, size=(500, 82))
    X[:, NAMES.index("depth_1")] = rng.integers(0, 2, 500)
    s = Scaler.fit(X)
    Z = s.transform(X)
    j = NAMES.index("top1_score")
    assert abs(Z[:, j].mean()) < 1e-6 and Z[:, j].std() == pytest.approx(1, abs=1e-5)
    assert np.array_equal(Z[:, NAMES.index("depth_1")], X[:, NAMES.index("depth_1")])   # one-hot left as is
    s.save(tmp_path / "s.json")
    assert np.allclose(Scaler.load(tmp_path / "s.json").transform(X), Z)


def test_sim_observation_is_84():
    from test_env import C_REF, synthetic, upper_mask
    from budgetrag.env import VecBudgetRAGEnv
    a = synthetic(Q=50)
    a.features = np.random.default_rng(1).normal(size=(50, len(a.paths), 82)).astype(np.float32)
    env = VecBudgetRAGEnv(a, upper_mask(a), C_REF, num_envs=8, seed=0)
    obs, info = env.reset(options={"qidx": np.arange(8), "budget": np.full(8, 4.0)})
    assert env.obs_dim == 84 and obs.shape == (8, 84) and np.isfinite(obs).all()
    assert np.allclose(obs[:, :82], a.features[np.arange(8), 0])
    assert np.allclose(obs[:, 82], (4.0 - a.reach[np.arange(8), 0]) / 4.0)
    assert np.allclose(obs[:, 83], np.log(4.0))
    obs, *_ = env.step(np.zeros(8, dtype=int))                     # RETRIEVE(3) -> node "3"
    assert np.allclose(obs[:, :82], a.features[np.arange(8), 1])


# ---- on the real cache (skipped until scripts/s08_features.py build has run) -------------------

def _out():
    return repo_path(load_config().features.out)


@pytest.mark.skipif(not (_out() / "features_raw.npy").exists(), reason="run scripts/s08_features.py build first")
def test_cache_features_finite_and_complete():
    cfg = load_config()
    X = np.load(_out() / "features_raw.npy")
    assert X.shape[1] == 82 and np.isfinite(X).all()
    assert X.shape[0] == 8625 * 15
    a = __import__("budgetrag.env", fromlist=["load_split"]).load_split(cfg, "val", features=True)
    assert a.features.shape == (500, 15, 82) and np.isfinite(a.features).all()


@pytest.mark.skipif(not (_out() / "features_raw.npy").exists()
                    or not (repo_path(load_config().env.gate.work) / "live_nodes.parquet").exists(),
                    reason="needs the Stage 7 gate's live nodes and the Stage 8 features")
def test_cache_equals_live_on_100_nodes():
    sys.path.insert(0, str(repo_path("scripts")))
    import s08_features
    s08_features.cmd_check(load_config())
    res = json.loads((_out() / "check.json").read_text())
    assert res["sample"]["nodes"] == 100 and res["sample"]["equal"] == 100, res["unequal_given_same_inputs"]
    assert res["features_equal_given_same_inputs"] == res["inputs_same"] and res["pass"]
    assert res["inputs_same"] >= 0.98 * res["live_nodes"]      # live LLM/search outputs that differ (Stage 7 gate)
