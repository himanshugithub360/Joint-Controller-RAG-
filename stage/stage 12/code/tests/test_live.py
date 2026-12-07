# ==============================================================================================
# Stage 12: Live fine-tuning
# Source: tests/test_live.py (reference copy; the code that runs is the original)
# Role in this stage: The live_ft tree is built with Stage 6's machinery in its own directories.
# ==============================================================================================

"""Stage 12: the live_ft tree is built with Stage 6's machinery in its own directories."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import s06_cache as s6  # noqa: E402
from s12_live import live_cfg  # noqa: E402

from budgetrag.config import load_config, repo_path  # noqa: E402


def test_live_config_points_the_cache_at_live_ft_only():
    base, cfg = load_config([]), live_cfg([])
    assert list(cfg.cache.splits) == ["live_ft"]
    assert repo_path(cfg.cache.work) != repo_path(base.cache.work)
    assert repo_path(cfg.cache.out) != repo_path(base.cache.out)
    assert list(s6.questions(cfg).split.unique()) == ["live_ft"] and len(s6.questions(cfg)) == 500


def test_live_job_dirs_sit_beside_stage6s():
    base, cfg = load_config([]), live_cfg([])
    assert s6.jobs_dir(base, 1).name == "r1"
    assert s6.jobs_dir(cfg, 1).name == "r12c1" and s6.round_tag(cfg, 3) == "12c3"
