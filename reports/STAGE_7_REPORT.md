# Stage 7 report: simulator, oracle and the faithfulness gate

## Setup

- Price view `primary`, c_ref = 45.68 micro-USD; actions ['RETRIEVE(3)', 'RETRIEVE(5)', 'ANSWER(S)', 'ANSWER(M)', 'ANSWER(L)'].
- Mask estimates: reports\stage6\mask_costs.json, the 95th percentile per action and depth (in c_ref):

| Action | Depth 0 | Depth 1 | Depth 2 | Depth 3 |
|---|---|---|---|---|
| RETRIEVE(3) | 0.84 | 1.35 | 1.65 | - |
| RETRIEVE(5) | 0.91 | 1.42 | 1.68 | - |
| ANSWER(S) | 0.07 | 0.10 | 0.18 | 0.22 |
| ANSWER(M) | 0.11 | 0.44 | 0.75 | 0.95 |
| ANSWER(L) | 0.40 | 1.16 | 1.88 | 2.35 |

## Simulator speed

200,704 steps of a uniform random policy over 4,096 parallel episodes in 0.11 s on one thread: **1,752,313 steps/s** (train_pool, depth 3, 1.56 steps per episode).

## Oracle and random policies by budget

F1 and mean cost (in c_ref) per test budget. *Oracle*: best within-budget path (the upper bound). *Masked oracle*: also allowed by the action mask at every step (the behaviour-cloning labels). *Best fixed*: the single path and tier with the best mean F1 when over-budget answers score 0. Random policies act uniformly among allowed actions (answer-leaning: ANSWER with p = 0.7; retrieve-leaning: p = 0.2). *Over* is the share of episodes whose real cost exceeds B_0.

| Split | B_0 | Oracle F1 | Cost | Masked oracle F1 | Cost | Best fixed | F1 | Uniform F1 | Cost | Over |
|---|---|---|---|---|---|---|---|---|---|---|
| val | 0.5 | 0.340 | 0.14 | 0.325 | 0.14 | root L | 0.277 | 0.201 | 0.18 | 0.80% |
| val | 1 | 0.557 | 0.34 | 0.358 | 0.16 | 3 S | 0.350 | 0.202 | 0.22 | 0.20% |
| val | 2 | 0.686 | 0.54 | 0.663 | 0.50 | 3 L | 0.506 | 0.279 | 0.54 | 0.00% |
| val | 4 | 0.723 | 0.72 | 0.720 | 0.69 | 3-5 L | 0.531 | 0.284 | 0.83 | 0.00% |
| val | 8 | 0.748 | 0.88 | 0.748 | 0.88 | 3-3-5 L | 0.571 | 0.291 | 0.94 | 0.00% |
| val | 12 | 0.748 | 0.88 | 0.748 | 0.88 | 3-3-5 L | 0.571 | 0.291 | 0.94 | 0.00% |
| train_pool | 0.5 | 0.345 | 0.14 | 0.333 | 0.14 | root L | 0.273 | 0.195 | 0.18 | 0.50% |
| train_pool | 1 | 0.530 | 0.33 | 0.362 | 0.16 | 3 S | 0.317 | 0.200 | 0.22 | 0.10% |
| train_pool | 2 | 0.673 | 0.54 | 0.652 | 0.49 | 3 L | 0.502 | 0.284 | 0.58 | 0.06% |
| train_pool | 4 | 0.726 | 0.75 | 0.723 | 0.73 | 3-3 L | 0.529 | 0.289 | 0.89 | 0.02% |
| train_pool | 8 | 0.739 | 0.84 | 0.739 | 0.84 | 5-5-3 L | 0.548 | 0.297 | 0.99 | 0.00% |
| train_pool | 12 | 0.739 | 0.84 | 0.739 | 0.84 | 5-5-3 L | 0.548 | 0.297 | 0.99 | 0.00% |
| test_nq | 0.5 | 0.354 | 0.16 | 0.328 | 0.15 | root L | 0.270 | 0.183 | 0.19 | 0.40% |
| test_nq | 1 | 0.531 | 0.34 | 0.373 | 0.18 | 3 S | 0.302 | 0.197 | 0.22 | 0.20% |
| test_nq | 2 | 0.702 | 0.59 | 0.686 | 0.56 | 3 L | 0.498 | 0.278 | 0.55 | 0.00% |
| test_nq | 4 | 0.746 | 0.85 | 0.740 | 0.81 | 5 L | 0.539 | 0.276 | 0.84 | 0.00% |
| test_nq | 8 | 0.756 | 0.95 | 0.756 | 0.95 | 5-5-5 L | 0.552 | 0.288 | 0.95 | 0.00% |
| test_nq | 12 | 0.756 | 0.95 | 0.756 | 0.95 | 5-5-5 L | 0.552 | 0.288 | 0.95 | 0.00% |
| test_hotpotqa | 0.5 | 0.349 | 0.14 | 0.338 | 0.13 | root L | 0.265 | 0.206 | 0.18 | 0.60% |
| test_hotpotqa | 1 | 0.458 | 0.26 | 0.360 | 0.15 | root L | 0.266 | 0.205 | 0.22 | 0.00% |
| test_hotpotqa | 2 | 0.575 | 0.45 | 0.555 | 0.41 | 3 L | 0.366 | 0.244 | 0.54 | 0.00% |
| test_hotpotqa | 4 | 0.635 | 0.70 | 0.630 | 0.67 | 3-5 L | 0.411 | 0.240 | 0.84 | 0.00% |
| test_hotpotqa | 8 | 0.647 | 0.79 | 0.647 | 0.79 | 3-3-5 L | 0.430 | 0.249 | 0.96 | 0.00% |
| test_hotpotqa | 12 | 0.647 | 0.79 | 0.647 | 0.79 | 3-3-5 L | 0.430 | 0.249 | 0.96 | 0.00% |
| test_triviaqa | 0.5 | 0.577 | 0.15 | 0.561 | 0.15 | root L | 0.486 | 0.356 | 0.17 | 0.00% |
| test_triviaqa | 1 | 0.724 | 0.29 | 0.600 | 0.18 | root L | 0.493 | 0.369 | 0.21 | 0.00% |
| test_triviaqa | 2 | 0.814 | 0.42 | 0.810 | 0.41 | 5 L | 0.671 | 0.422 | 0.53 | 0.00% |
| test_triviaqa | 4 | 0.845 | 0.58 | 0.842 | 0.55 | 3-3 L | 0.724 | 0.431 | 0.81 | 0.00% |
| test_triviaqa | 8 | 0.847 | 0.62 | 0.847 | 0.62 | 3-3-3 L | 0.725 | 0.447 | 0.92 | 0.00% |
| test_triviaqa | 12 | 0.847 | 0.62 | 0.847 | 0.62 | 3-3-3 L | 0.725 | 0.447 | 0.92 | 0.00% |
| test_popqa | 0.5 | 0.244 | 0.11 | 0.242 | 0.11 | root L | 0.178 | 0.140 | 0.16 | 0.60% |
| test_popqa | 1 | 0.542 | 0.37 | 0.326 | 0.18 | 3 S | 0.425 | 0.168 | 0.22 | 0.00% |
| test_popqa | 2 | 0.633 | 0.50 | 0.617 | 0.46 | 3 L | 0.485 | 0.271 | 0.52 | 0.00% |
| test_popqa | 4 | 0.673 | 0.64 | 0.671 | 0.63 | 3-3 L | 0.498 | 0.258 | 0.81 | 0.00% |
| test_popqa | 8 | 0.686 | 0.71 | 0.686 | 0.71 | 5-5-5 L | 0.521 | 0.266 | 0.91 | 0.00% |
| test_popqa | 12 | 0.686 | 0.71 | 0.686 | 0.71 | 5-5-5 L | 0.521 | 0.266 | 0.91 | 0.00% |
| test_2wikimultihopqa | 0.5 | 0.440 | 0.14 | 0.437 | 0.13 | root L | 0.301 | 0.263 | 0.18 | 0.60% |
| test_2wikimultihopqa | 1 | 0.500 | 0.21 | 0.452 | 0.15 | root L | 0.317 | 0.254 | 0.24 | 0.00% |
| test_2wikimultihopqa | 2 | 0.581 | 0.34 | 0.571 | 0.32 | 3 L | 0.319 | 0.267 | 0.54 | 0.00% |
| test_2wikimultihopqa | 4 | 0.652 | 0.64 | 0.646 | 0.61 | 3-3 L | 0.371 | 0.269 | 0.85 | 0.00% |
| test_2wikimultihopqa | 8 | 0.667 | 0.75 | 0.667 | 0.75 | 3-5-5 L | 0.399 | 0.277 | 0.97 | 0.00% |
| test_2wikimultihopqa | 12 | 0.667 | 0.75 | 0.667 | 0.75 | 3-5-5 L | 0.399 | 0.277 | 0.97 | 0.00% |
| test_musique | 0.5 | 0.181 | 0.14 | 0.165 | 0.14 | root L | 0.120 | 0.079 | 0.18 | 0.40% |
| test_musique | 1 | 0.209 | 0.18 | 0.185 | 0.15 | root L | 0.123 | 0.087 | 0.21 | 0.00% |
| test_musique | 2 | 0.282 | 0.35 | 0.263 | 0.28 | 3 L | 0.127 | 0.079 | 0.54 | 0.00% |
| test_musique | 4 | 0.345 | 0.70 | 0.331 | 0.62 | 3-5 L | 0.170 | 0.084 | 0.83 | 0.00% |
| test_musique | 8 | 0.372 | 0.94 | 0.372 | 0.94 | 3-3-5 L | 0.175 | 0.087 | 0.96 | 0.00% |
| test_musique | 12 | 0.372 | 0.94 | 0.372 | 0.94 | 3-3-5 L | 0.175 | 0.087 | 0.96 | 0.00% |
| test_bamboogle | 0.5 | 0.205 | 0.14 | 0.181 | 0.13 | root L | 0.155 | 0.086 | 0.17 | 0.80% |
| test_bamboogle | 1 | 0.271 | 0.22 | 0.222 | 0.16 | root L | 0.170 | 0.094 | 0.19 | 0.00% |
| test_bamboogle | 2 | 0.482 | 0.53 | 0.451 | 0.46 | 3 L | 0.325 | 0.123 | 0.53 | 0.80% |
| test_bamboogle | 4 | 0.549 | 0.81 | 0.541 | 0.78 | 3 L | 0.325 | 0.129 | 0.71 | 0.00% |
| test_bamboogle | 8 | 0.564 | 0.92 | 0.564 | 0.92 | 3-5-3 L | 0.329 | 0.134 | 0.77 | 0.00% |
| test_bamboogle | 12 | 0.564 | 0.92 | 0.564 | 0.92 | 3-5-3 L | 0.329 | 0.134 | 0.77 | 0.00% |

Largest over-budget share of each random policy across budgets and splits: uniform 0.80%, answer-leaning 1.60%, retrieve-leaning 1.60%. The mask uses percentile estimates, so a call dearer than its percentile can overspend; the fallback ANSWER(S) at the smallest budgets does too.

## Faithfulness gate

1500 episodes (500 validation questions x 3 random policies) run live (fresh E5 search, every LLM call re-run on Kaggle) and in the simulator.

- Identical answers: **99.20%** (rule: at least 99%).
- Mean cost: live 1.195 vs simulated 1.195 c_ref, difference **0.020%** (rule: under 1%).
- Identical F1: 99.67%; identical evidence per node: 99.53%; identical helper outputs: 99.07%; identical tier answers (raw text): 99.20%.
- Live episodes whose actions the live mask would not have allowed: 0.

Gate: **PASS**.

## Checks

- episodes end within max_depth + 1 steps: **yes**
- oracle F1 >= every fixed path's F1 at the same budget: **yes**

## Done when

- The gate passes: **yes**.
- The simulator runs at least 10,000 steps per second on one core: **yes**.
