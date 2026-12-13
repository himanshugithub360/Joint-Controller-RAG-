# ====================================================================================================
# Stage 16: Packaging, release and thesis writing
# Source: scripts/s16_reproduce.py (reference copy; the code that runs is the original)
# Role in this stage: Final check: reruns a released checkpoint on one test set and budget and compares with the table.
# ====================================================================================================

"""Stage 16 final check: reproduce one main-table cell from the released checkpoint.

    python scripts/s16_reproduce.py                          # NQ, budget 2 x c_ref, seed 0 (the plan's example)
    python scripts/s16_reproduce.py --dataset=musique --budget=4 --seed=3
    python scripts/s16_reproduce.py cache.out=D:/budgetrag/cache     # where the outcome cache was rebuilt

Inputs a fresh clone has: the released controller checkpoint (reports/stage12/final_seed<s>.pt), the
mask table (reports/stage6/mask_costs.json), c_ref (reports/stage5/budgets.json), the feature scaler
(reports/stage16/scaler.json) and the expected value (reports/stage15/data/seeds.parquet, written by
Stage 15 from the Stage 14 test rows). The one input it does not have is the outcome cache of the test
set: its licences (Qwen2.5-3B research licence, CC BY-SA 4.0 questions) keep it out of the release, so it
is rebuilt with scripts/s06_cache.py (THIRD_PARTY.md) and pointed to with cache.out=...

The check runs the checkpoint greedily on every question of the test set at that budget, exactly as
Stage 14 did, and compares mean F1 and mean cost with the table. Exit code 0 = reproduced.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from budgetrag.config import load_config, repo_path  # noqa: E402
from budgetrag.controller.bc import greedy_policy  # noqa: E402
from budgetrag.controller.variants import load_variant  # noqa: E402
from budgetrag.env import load_mask  # noqa: E402
from budgetrag.env.arrays import load_split  # noqa: E402
from budgetrag.env.sim import rollout  # noqa: E402

TOL = 1e-9


def main(argv: list[str]) -> int:
    opts = {k[2:]: v for k, v in (x.split("=", 1) for x in argv if x.startswith("--"))}
    ds, budget, seed = opts.get("dataset", "nq"), float(opts.get("budget", 2)), int(opts.get("seed", 0))
    over = [x for x in argv if not x.startswith("--")]
    rep = ROOT / "reports"
    cfg = load_config(over + [f"features.out={(rep / 'stage16').as_posix()}"])
    view = str(cfg.env.view)
    cr = float(json.loads((rep / "stage5" / "budgets.json").read_text(encoding="utf-8"))[view]["c_ref"])
    ck = torch.load(rep / "stage12" / f"final_seed{seed}.pt", map_location="cpu", weights_only=False)
    net = load_variant(ck)
    a = load_split(cfg, f"test_{ds}", view, features=True)
    m = load_mask(cfg, view)
    q = np.arange(len(a.qids))
    r = rollout(a, m, cr, greedy_policy(net), q, np.full(len(q), budget * cr))
    f1, cost = float(r["f1"].mean()), float(r["cost"].mean() / cr)
    s = pd.read_parquet(rep / "stage15" / "data" / "seeds.parquet")
    row = s[(s.view == view) & (s.method == "Ours (Stage 12 final)") & (s.seed == seed) & (s.dataset == ds)
            & (np.isclose(s.budget, budget))]
    if len(row) != 1:
        print(f"no table cell for {ds}, budget {budget:g}, seed {seed}")
        return 2
    want_f1, want_cost = float(row.f1.iloc[0]), float(row.cost.iloc[0])
    ok = abs(f1 - want_f1) < TOL and abs(cost - want_cost) < 1e-6
    out = {"dataset": ds, "budget": budget, "seed": seed, "questions": int(len(q)), "checkpoint": f"final_seed{seed}.pt",
           "cache": str(repo_path(cfg.cache.out)), "f1": f1, "table_f1": want_f1, "cost_cref": cost,
           "table_cost_cref": want_cost, "reproduced": bool(ok)}
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
