# ================================================================================
# Stage 15: Statistics, figures and tables
# Source: tests/test_stats.py (reference copy; the code that runs is the original)
# Role in this stage: AUC weights, t-intervals, bootstrap and Holm.
# ================================================================================

"""Stage 15: AUC weights, seed intervals, paired bootstrap and Holm correction."""

from __future__ import annotations

import numpy as np
import pytest

from budgetrag.eval.curves import auc
from budgetrag.eval.stats import auc_weights, holm, paired_bootstrap, seed_ci

MULTS = [0.5, 1, 2, 4, 8, 12]


def test_auc_weights_reproduce_auc():
    rng = np.random.default_rng(0)
    for _ in range(5):
        f1 = rng.random(6)
        assert auc_weights(MULTS) @ f1 == pytest.approx(auc(MULTS, f1))
    assert auc_weights(MULTS).sum() == pytest.approx(1.0)


def test_seed_ci_matches_t_interval():
    m, h = seed_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0 and h == pytest.approx(2.776445 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5), rel=1e-5)
    assert seed_ci([0.4]) == (0.4, 0.0)


def test_paired_bootstrap_detects_a_shift_and_not_noise():
    rng = np.random.default_rng(1)
    b = rng.random(400)
    r = paired_bootstrap(b + 0.05, b, n=2000)
    assert r["diff"] == pytest.approx(0.05) and r["lo"] > 0 and r["p"] < 0.01
    r0 = paired_bootstrap(b + rng.normal(0, 0.01, 400), b, n=2000)
    assert r0["lo"] < 0 < r0["hi"] or abs(r0["diff"]) < 0.002


def test_holm_is_monotone_and_bounded():
    p = [0.01, 0.04, 0.03, 0.5]
    a = holm(p)
    assert a[0] == pytest.approx(0.04) and a[2] == pytest.approx(0.09) and a[1] == pytest.approx(0.09)
    assert a[3] == pytest.approx(0.5) and (a >= np.asarray(p)).all() and (a <= 1).all()
