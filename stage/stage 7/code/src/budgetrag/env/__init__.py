# ==========================================================================================
# Stage 7: Simulator, oracle and the faithfulness gate
# Source: src/budgetrag/env/__init__.py (reference copy; the code that runs is the original)
# Role in this stage: Package marker for the simulator.
# ==========================================================================================

"""Stage 7: the cache simulator, the action mask, the oracle and random policies.

arrays    the outcome cache of one split as NumPy arrays indexed by (question, node, tier)
mask      the hard-budget action mask from the 95th-percentile cost estimates
sim       BudgetRAGEnv (gymnasium.Env) and VecBudgetRAGEnv (NumPy, thousands of episodes at once)
oracle    the best within-budget path per (question, budget), cheapest among ties
policies  seeded random policies (faithfulness gate, sanity baselines)

Actions: 0..nK-1 = RETRIEVE(K) for K in retrieval.K_choices, then ANSWER(tier) per answer tier.
"""

from budgetrag.env.arrays import CacheArrays, action_names, load_split
from budgetrag.env.mask import MaskTable, load_mask, mask_rows
from budgetrag.env.oracle import oracle
from budgetrag.env.policies import RandomPolicy, gate_policies
from budgetrag.env.sim import BudgetRAGEnv, VecBudgetRAGEnv, rollout

__all__ = ["CacheArrays", "action_names", "load_split", "MaskTable", "load_mask", "mask_rows", "oracle",
           "RandomPolicy", "gate_policies", "BudgetRAGEnv", "VecBudgetRAGEnv", "rollout"]
