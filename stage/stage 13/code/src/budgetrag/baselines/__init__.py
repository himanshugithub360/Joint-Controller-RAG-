# ================================================================================================
# Stage 13: Baselines
# Source: src/budgetrag/baselines/__init__.py (reference copy; the code that runs is the original)
# Role in this stage: Package marker for the baselines.
# ================================================================================================

"""Stage 13: comparison methods.

policies   rule-based policies over the simulator (B1-B6, B8) with one budget-fallback rule
cascade    B7, FrugalGPT-style S -> M -> L cascade on answer log-probs
routellm   B6, RouteLLM's mf router trained with its own code on our tier labels
restrict   B9 / B10, the action mask with the tier or the depth taken away from the controller
run        episodes -> per-question rows, result curves, per-budget knob selection on the train pool
"""

from budgetrag.baselines.cascade import cascade_frame
from budgetrag.baselines.policies import ConfidenceStop, PlanPolicy, with_fallback
from budgetrag.baselines.restrict import RestrictedMask
from budgetrag.baselines.run import curve, episodes, select_per_budget

__all__ = ["cascade_frame", "ConfidenceStop", "PlanPolicy", "with_fallback", "RestrictedMask", "curve", "episodes",
           "select_per_budget"]
