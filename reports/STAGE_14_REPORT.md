# Stage 14 report: evaluation on the held-out test sets

Seven test sets (NQ 500, HotpotQA 500, TriviaQA 500, PopQA 500, 2Wiki 500, MuSiQue 500, Bamboogle 125 questions; 3,125 in all), six test budgets 0.5, 1, 2, 4, 8, 12 x c_ref, five seeds for every trained method. Every number on this page is on test questions that no stage before this one read.

Freeze: code, configs and prompts hashed at 2026-12-07 22:10:20 (git b40e180, sha256 1e7d74cc2d25 over 81 files); every test run checked the hash first and recorded the sha256 of each checkpoint it read (25 in the main run).

## Summary

- **E1, joint control at matched cost: not supported on test.** Our controller's mean AUC over the seven test sets is 0.347 ± 0.003 (five seeds); 6 of the 9 baselines B1-B8 and B11 score higher, the best being B5 confidence stop (chosen per budget) at 0.359 (-0.012). Our own network with the tier fixed to L (B9) reaches 0.366. On validation the two were tied (ours 0.437, B5 confidence stop 0.437, Stage 13), so the controller lost 0.090 AUC from validation to test against 0.078 for that baseline. The oracle (0.556) still shows the headroom is there.
- **E5, generalisation:** ours drops 0.040 AUC from the two training datasets to the five unseen ones, B5 confidence stop drops 0.052; ours trails it by 0.020 in-domain and 0.008 on unseen sets, so the gap is not specific to new domains.
- **E2, one policy for all budgets:** against six policies each trained at one budget, the single budget-conditioned policy is -0.015 F1 on average (-0.030 to -0.005 across budgets); outside the training range it keeps working (F1 0.202 at 0.35 and 0.415 at 16 x c_ref, against 0.244 and 0.417 at the range ends).
- **E3, spend by difficulty: not supported.** At 4 x c_ref our controller searches 2.00, 2.01, 2.00 times on 2-, 3- and 4-hop MuSiQue questions and 1.95, 2.00, 1.98 times on Adaptive-RAG classes A, B, C: its depth follows the budget, not the question.
- **E4, ablations:** the largest loss is with no budget input (-0.012 AUC); the largest gain with no query embedding (+0.017, mean AUC 0.364 against 0.359 for B5 confidence stop). 9 of 12 variants are within 0.005 of the full controller.
- **Efficiency:** per question our controller uses 3,115 input tokens, 4.2 calls and 0.96 s (P95 2.26 s) for F1 0.365; B5 confidence stop uses 3,770, 4.1 and 1.06 s for 0.376. Ours over-searches on 17% of questions (oracle 1%).

## E1: does joint control win at matched cost?

AUC of F1 against log2(B_0 / c_ref) over the six test budgets, per test set (mean of seeds) and the mean of the seven sets (± standard deviation over the five seeds). "Hard" scores an over-budget answer 0. Baselines B1-B8 use the knob chosen per budget on the training pool (Stage 13's rule).

| Method | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle | Mean AUC | Mean AUC (hard) | Over budget |
|---|---|---|---|---|---|---|---|---|---|---|
| Oracle | 0.649 | 0.555 | 0.783 | 0.592 | 0.584 | 0.290 | 0.440 | 0.556 | 0.556 | 0.0% |
| Ours (Stage 12 final) | 0.418 | 0.334 | 0.609 | 0.396 | 0.327 | 0.128 | 0.219 | 0.347 ± 0.003 | 0.347 | 0.3% |
| B1 no retrieval (chosen per budget) | 0.277 | 0.265 | 0.492 | 0.181 | 0.318 | 0.121 | 0.167 | 0.260 | 0.260 | 0.3% |
| B2 single-step (chosen per budget) | 0.443 | 0.343 | 0.629 | 0.382 | 0.325 | 0.121 | 0.253 | 0.357 | 0.356 | 0.3% |
| B3 fixed 3-step (chosen per budget) | 0.423 | 0.340 | 0.601 | 0.378 | 0.338 | 0.125 | 0.241 | 0.349 | 0.348 | 0.4% |
| B4 Adaptive-RAG classifier depth (chosen per budget) | 0.443 | 0.348 | 0.620 | 0.381 | 0.350 | 0.126 | 0.237 | 0.358 | 0.357 | 0.4% |
| B5 confidence stop (chosen per budget) | 0.438 | 0.353 | 0.616 | 0.399 | 0.347 | 0.122 | 0.237 | 0.359 | 0.358 | 0.4% |
| B6 RouteLLM mf tier router (chosen per budget) | 0.440 | 0.346 | 0.630 | 0.381 | 0.324 | 0.118 | 0.238 | 0.354 | 0.354 | 0.3% |
| B7 FrugalGPT cascade (chosen per budget) | 0.429 | 0.338 | 0.619 | 0.376 | 0.309 | 0.118 | 0.224 | 0.344 | 0.344 | 0.1% |
| B8 classifier depth + RouteLLM tier (chosen per budget) | 0.443 | 0.348 | 0.620 | 0.381 | 0.350 | 0.126 | 0.237 | 0.358 | 0.357 | 0.4% |
| B9 ours, tier fixed to L | 0.445 | 0.353 | 0.634 | 0.396 | 0.346 | 0.138 | 0.252 | 0.366 ± 0.002 | 0.359 | 2.0% |
| B9 ours, tier fixed to M | 0.402 | 0.304 | 0.569 | 0.380 | 0.287 | 0.117 | 0.172 | 0.319 ± 0.002 | 0.308 | 3.2% |
| B9 ours, tier fixed to S | 0.253 | 0.188 | 0.373 | 0.332 | 0.235 | 0.065 | 0.097 | 0.220 ± 0.001 | 0.220 | 0.0% |
| B10 ours, depth fixed to 1 with K = 5 | 0.440 | 0.346 | 0.630 | 0.381 | 0.324 | 0.118 | 0.238 | 0.354 ± 0.000 | 0.354 | 0.3% |
| B11 random at matched cost | 0.334 | 0.260 | 0.491 | 0.354 | 0.276 | 0.100 | 0.168 | 0.283 ± 0.003 | 0.283 | 0.1% |

Ours: mean AUC 0.347; best baseline B5 confidence stop (chosen per budget) 0.359 (difference -0.012); oracle 0.556.

F1 at each test budget, mean of the seven test sets (mean cost in c_ref in brackets):

| Method | 0.5 | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|---|
| Oracle | 0.336 (0.14) | 0.462 (0.27) | 0.581 (0.46) | 0.635 (0.70) | 0.648 (0.81) | 0.648 (0.81) |
| Ours (Stage 12 final) | 0.244 (0.26) | 0.253 (0.38) | 0.372 (1.30) | 0.393 (2.85) | 0.417 (4.30) | 0.417 (4.66) |
| B1 no retrieval (chosen per budget) | 0.249 (0.28) | 0.261 (0.30) | 0.261 (0.30) | 0.261 (0.30) | 0.261 (0.30) | 0.261 (0.30) |
| B2 single-step (chosen per budget) | 0.249 (0.28) | 0.261 (0.30) | 0.385 (1.39) | 0.414 (1.89) | 0.414 (1.89) | 0.414 (1.89) |
| B3 fixed 3-step (chosen per budget) | 0.249 (0.28) | 0.261 (0.30) | 0.385 (1.39) | 0.357 (3.23) | 0.436 (5.79) | 0.436 (5.79) |
| B4 Adaptive-RAG classifier depth (chosen per budget) | 0.249 (0.28) | 0.261 (0.30) | 0.389 (1.30) | 0.398 (2.35) | 0.431 (3.58) | 0.431 (3.58) |
| B5 confidence stop (chosen per budget) | 0.249 (0.28) | 0.268 (0.34) | 0.387 (1.36) | 0.392 (2.07) | 0.436 (5.68) | 0.436 (5.68) |
| B6 RouteLLM mf tier router (chosen per budget) | 0.249 (0.28) | 0.261 (0.30) | 0.373 (1.42) | 0.414 (1.89) | 0.414 (1.89) | 0.414 (1.89) |
| B7 FrugalGPT cascade (chosen per budget) | 0.203 (0.17) | 0.257 (0.39) | 0.359 (1.36) | 0.414 (2.32) | 0.414 (2.32) | 0.414 (2.32) |
| B8 classifier depth + RouteLLM tier (chosen per budget) | 0.249 (0.28) | 0.261 (0.30) | 0.389 (1.30) | 0.398 (2.35) | 0.431 (3.58) | 0.431 (3.58) |
| B9 ours, tier fixed to L | 0.261 (0.30) | 0.274 (0.37) | 0.394 (1.25) | 0.413 (2.25) | 0.430 (3.86) | 0.434 (4.74) |
| B9 ours, tier fixed to M | 0.203 (0.15) | 0.227 (0.32) | 0.357 (1.05) | 0.369 (2.39) | 0.375 (2.95) | 0.377 (3.24) |
| B9 ours, tier fixed to S | 0.108 (0.11) | 0.137 (0.26) | 0.265 (0.90) | 0.265 (1.93) | 0.267 (2.19) | 0.268 (2.27) |
| B10 ours, depth fixed to 1 with K = 5 | 0.249 (0.28) | 0.261 (0.30) | 0.373 (1.42) | 0.415 (1.89) | 0.415 (1.89) | 0.415 (1.89) |
| B11 random at matched cost | 0.186 (0.18) | 0.199 (0.34) | 0.328 (1.14) | 0.288 (2.85) | 0.360 (4.29) | 0.362 (4.43) |

B12 Search-R1 (released checkpoints, no budget input; Stage 13 for NQ and HotpotQA, five Kaggle rounds in this stage for the other sets) on 7 test sets. "As run" keeps every answer whatever it cost; "hard budget" scores an answer over the budget 0:

| Method | AUC (as run) | AUC (hard budget) | F1 unconstrained | Cost (c_ref) | Searches |
|---|---|---|---|---|---|
| B12 Search-R1 3B GRPO | 0.361 | 0.234 | 0.377 | 2.12 | 1.00 |
| B12 Search-R1 3B PPO | 0.358 | 0.247 | 0.380 | 1.35 | 0.93 |
| B12 Search-R1 7B GRPO | 0.498 | 0.081 | 0.493 | 9.84 | 1.69 |
| B12 Search-R1 7B PPO | 0.506 | 0.082 | 0.499 | 10.88 | 2.53 |
| B5 confidence stop (chosen per budget) | 0.359 | 0.358 | - | - | - |
| Oracle | 0.556 | 0.556 | - | - | - |
| Ours (Stage 12 final) | 0.347 | 0.347 | - | - | - |

## E5: does it generalise beyond the training datasets?

The controller and every learned baseline were trained on NQ and HotpotQA questions only. Mean AUC over the two in-domain test sets and over the five unseen ones:

| Method | In-domain (NQ, HotpotQA) | Unseen (5 sets) | Gap | Share of oracle, unseen |
|---|---|---|---|---|
| Oracle | 0.602 | 0.538 | -0.064 | 1.00 |
| Ours (Stage 12 final) | 0.376 | 0.336 | -0.040 | 0.62 |
| B1 no retrieval (chosen per budget) | 0.271 | 0.256 | -0.015 | 0.48 |
| B2 single-step (chosen per budget) | 0.393 | 0.342 | -0.051 | 0.64 |
| B3 fixed 3-step (chosen per budget) | 0.382 | 0.336 | -0.045 | 0.63 |
| B4 Adaptive-RAG classifier depth (chosen per budget) | 0.396 | 0.343 | -0.053 | 0.64 |
| B5 confidence stop (chosen per budget) | 0.396 | 0.344 | -0.052 | 0.64 |
| B6 RouteLLM mf tier router (chosen per budget) | 0.393 | 0.338 | -0.055 | 0.63 |
| B7 FrugalGPT cascade (chosen per budget) | 0.383 | 0.329 | -0.054 | 0.61 |
| B8 classifier depth + RouteLLM tier (chosen per budget) | 0.396 | 0.343 | -0.053 | 0.64 |
| B9 ours, tier fixed to L | 0.399 | 0.353 | -0.046 | 0.66 |
| B9 ours, tier fixed to M | 0.353 | 0.305 | -0.049 | 0.57 |
| B9 ours, tier fixed to S | 0.220 | 0.220 | 0.000 | 0.41 |
| B10 ours, depth fixed to 1 with K = 5 | 0.393 | 0.338 | -0.055 | 0.63 |
| B11 random at matched cost | 0.297 | 0.278 | -0.019 | 0.52 |

## E2: does one budget-conditioned policy work at every budget?

Mean F1 over the seven test sets at each budget (x c_ref). 0.35, 16 lie outside the training range U[0.5, 12]; the per-budget policies (Stage 10 recipe with labels at that one budget, chosen on validation at it) exist only at the six test budgets.

| Method | 0.35 | 0.5 | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| Ours (Stage 12 final) (one policy, all budgets) | 0.202 ± 0.001 | 0.244 ± 0.003 | 0.253 ± 0.004 | 0.372 ± 0.003 | 0.393 ± 0.005 | 0.417 ± 0.002 | 0.417 ± 0.004 | 0.415 ± 0.005 |
| B5 confidence stop (chosen per budget) | 0.203 | 0.249 | 0.268 | 0.387 | 0.392 | 0.436 | 0.436 | 0.436 |
| Oracle | 0.322 | 0.336 | 0.462 | 0.581 | 0.635 | 0.648 | 0.648 | 0.648 |
| One policy per budget (trained at that budget only) | - | 0.249 ± 0.000 | 0.262 ± 0.001 | 0.385 ± 0.000 | 0.423 ± 0.001 | 0.435 ± 0.002 | 0.433 ± 0.005 | - |

## E3: is spend allocated by difficulty?

Our controller (all five seeds) and the oracle, grouped by MuSiQue hop count and by the Adaptive-RAG class of the question (A no retrieval, B single-step, C multi-step; Stage 8 classifier, all test sets), at three budgets:

| Policy | Group | Budget | Questions | Searches | L share | Cost (c_ref) | F1 |
|---|---|---|---|---|---|---|---|
| Ours | 2-hop | 2 | 274 | 0.98 | 0.41 | 1.31 | 0.143 |
| Ours | 2-hop | 4 | 274 | 2.00 | 0.59 | 2.89 | 0.189 |
| Ours | 2-hop | 12 | 274 | 2.90 | 0.80 | 4.77 | 0.216 |
| Ours | 3-hop | 2 | 156 | 0.97 | 0.45 | 1.31 | 0.083 |
| Ours | 3-hop | 4 | 156 | 2.01 | 0.53 | 2.90 | 0.079 |
| Ours | 3-hop | 12 | 156 | 2.88 | 0.82 | 4.91 | 0.115 |
| Ours | 4-hop | 2 | 70 | 1.00 | 0.39 | 1.32 | 0.051 |
| Ours | 4-hop | 4 | 70 | 2.00 | 0.43 | 2.84 | 0.073 |
| Ours | 4-hop | 12 | 70 | 2.91 | 0.66 | 4.81 | 0.037 |
| Ours | class A | 2 | 256 | 0.84 | 0.68 | 1.22 | 0.522 |
| Ours | class A | 4 | 256 | 1.95 | 0.66 | 2.78 | 0.554 |
| Ours | class A | 12 | 256 | 2.88 | 0.83 | 4.66 | 0.560 |
| Ours | class B | 2 | 1512 | 0.98 | 0.45 | 1.30 | 0.483 |
| Ours | class B | 4 | 1512 | 2.00 | 0.59 | 2.80 | 0.504 |
| Ours | class B | 12 | 1512 | 2.89 | 0.70 | 4.49 | 0.523 |
| Ours | class C | 2 | 1357 | 0.98 | 0.43 | 1.32 | 0.256 |
| Ours | class C | 4 | 1357 | 1.98 | 0.59 | 2.90 | 0.275 |
| Ours | class C | 12 | 1357 | 2.89 | 0.81 | 4.86 | 0.312 |
| Oracle | 2-hop | 2 | 274 | 0.24 | 0.18 | 0.40 | 0.356 |
| Oracle | 2-hop | 4 | 274 | 0.52 | 0.19 | 0.75 | 0.426 |
| Oracle | 2-hop | 12 | 274 | 0.65 | 0.19 | 0.97 | 0.450 |
| Oracle | 3-hop | 2 | 156 | 0.15 | 0.16 | 0.30 | 0.223 |
| Oracle | 3-hop | 4 | 156 | 0.42 | 0.19 | 0.67 | 0.283 |
| Oracle | 3-hop | 12 | 156 | 0.56 | 0.22 | 0.94 | 0.318 |
| Oracle | 4-hop | 2 | 70 | 0.11 | 0.09 | 0.27 | 0.125 |
| Oracle | 4-hop | 4 | 70 | 0.31 | 0.09 | 0.52 | 0.166 |
| Oracle | 4-hop | 12 | 70 | 0.51 | 0.09 | 0.84 | 0.189 |
| Oracle | class A | 2 | 256 | 0.16 | 0.12 | 0.27 | 0.897 |
| Oracle | class A | 4 | 256 | 0.23 | 0.12 | 0.36 | 0.923 |
| Oracle | class A | 12 | 256 | 0.23 | 0.12 | 0.36 | 0.923 |
| Oracle | class B | 2 | 1512 | 0.39 | 0.17 | 0.50 | 0.677 |
| Oracle | class B | 4 | 1512 | 0.56 | 0.19 | 0.73 | 0.720 |
| Oracle | class B | 12 | 1512 | 0.62 | 0.19 | 0.83 | 0.732 |
| Oracle | class C | 2 | 1357 | 0.29 | 0.15 | 0.42 | 0.442 |
| Oracle | class C | 4 | 1357 | 0.51 | 0.16 | 0.70 | 0.510 |
| Oracle | class C | 12 | 1357 | 0.59 | 0.17 | 0.85 | 0.527 |

## E4: which parts matter?

Each variant is retrained with the Stage 10 recipe (five seeds, chosen on validation) with one part removed, except the two PPO variants (Stage 11 recipe) and the two earlier checkpoints. Mean AUC over the seven test sets; Δ against the full controller. The no-mask variant was chosen on validation by its hard-budget AUC.

| Variant | Mean AUC | Δ AUC | Mean AUC (hard) | Over budget |
|---|---|---|---|---|
| Full controller (Stage 12 final) | 0.347 ± 0.003 | - | 0.347 | 0.3% |
| no budget input (B_t / B_0 and log B_0 / c_ref zeroed) | 0.335 ± 0.004 | -0.012 | 0.335 | 0.3% |
| no query embedding (64 PCA features zeroed) | 0.364 ± 0.001 | +0.017 | 0.364 | 0.4% |
| no complexity features (4) | 0.343 ± 0.001 | -0.004 | 0.343 | 0.3% |
| no evidence features (6) | 0.344 ± 0.001 | -0.003 | 0.344 | 0.3% |
| no answer-confidence features (3) | 0.344 ± 0.003 | -0.003 | 0.344 | 0.3% |
| no progress features (5) | 0.343 ± 0.002 | -0.004 | 0.343 | 0.3% |
| no shared trunk (one trunk per head) | 0.344 ± 0.002 | -0.003 | 0.344 | 0.2% |
| no action mask (budget learned from the inputs only) | 0.353 ± 0.002 | +0.006 | 0.348 | 1.9% |
| no PPO and no live fine-tuning (Stage 10 BC) | 0.345 ± 0.003 | -0.002 | 0.345 | 0.3% |
| no live fine-tuning (Stage 11) | 0.346 ± 0.003 | -0.001 | 0.346 | 0.3% |
| PPO with a fixed cost penalty (lambda held at 0.1) instead of the Lagrangian | 0.347 ± 0.002 | -0.000 | 0.347 | 0.3% |
| PPO-Lagrangian from a random network (no behaviour-cloning warm start) | 0.347 ± 0.003 | +0.000 | 0.347 | 0.2% |

## E6: is it robust to the price table?

The same policies re-run with the secondary price table (Fireworks serverless size bands) and with GPU-seconds x rate as the cost; budgets are multiples of each view's own c_ref, baselines re-choose their knob per budget on the training pool under that view, our controller is not retrained. Mean AUC over the seven test sets:

| Method | primary | GPU-seconds | Fireworks size bands | rank (primary) | rank (gpu) | rank (secondary) |
|---|---|---|---|---|---|---|
| Oracle | 0.556 | 0.555 | 0.527 | 1 | 1 | 1 |
| Ours (Stage 12 final) | 0.347 | 0.336 | 0.338 | 8 | 9 | 8 |
| B1 no retrieval (chosen per budget) | 0.260 | 0.261 | 0.261 | 10 | 10 | 10 |
| B2 single-step (chosen per budget) | 0.357 | 0.353 | 0.352 | 5 | 5 | 6 |
| B3 fixed 3-step (chosen per budget) | 0.349 | 0.351 | 0.358 | 7 | 7 | 3 |
| B4 Adaptive-RAG classifier depth (chosen per budget) | 0.358 | 0.357 | 0.356 | 3 | 3 | 4 |
| B5 confidence stop (chosen per budget) | 0.359 | 0.365 | 0.360 | 2 | 2 | 2 |
| B6 RouteLLM mf tier router (chosen per budget) | 0.354 | 0.352 | 0.352 | 6 | 6 | 6 |
| B7 FrugalGPT cascade (chosen per budget) | 0.344 | 0.350 | 0.331 | 9 | 8 | 9 |
| B8 classifier depth + RouteLLM tier (chosen per budget) | 0.358 | 0.357 | 0.356 | 3 | 3 | 4 |

Not run (lite profile): the BM25 retriever (needs a BM25 outcome cache, i.e. Stage 6 rebuilt with a second index, about 41 Kaggle GPU-hours) and a 72B tier (does not fit two T4s).

## Efficiency and search behaviour

Per question, averaged over the six test budgets, the seven test sets and the seeds. Tokens and calls count every LLM call on the path (helper and answer); latency is estimated from the logged generation time of those calls plus 0.254 s per E5 search (budgetrag.eval.run), on the fixed Kaggle 2x T4 setup. SD, OSR, SE as defined in scripts/s14_report.py.

| method | F1 | SD | OSR | SE | tokens in | tokens out | calls | latency mean (s) | latency P95 (s) | violated | L share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Oracle | 0.565 | 0.360 | 0.011 | 0.416 | 728 | 23 | 2.436 | 0.208 | 0.967 | 0.000 | 0.157 |
| Ours (Stage 12 final) | 0.365 | 1.444 | 0.168 | 0.149 | 3,115 | 48 | 4.201 | 0.964 | 2.256 | 0.002 | 0.674 |
| B1 no retrieval (chosen per budget) | 0.271 | 0.000 | 0.000 | 0.271 | 169 | 16 | 2.000 | 0.042 | 0.050 | 0.002 | 0.976 |
| B2 single-step (chosen per budget) | 0.369 | 0.667 | 0.087 | 0.222 | 1,194 | 24 | 2.667 | 0.455 | 0.746 | 0.003 | 0.931 |
| B3 fixed 3-step (chosen per budget) | 0.368 | 1.538 | 0.175 | 0.145 | 4,353 | 52 | 4.409 | 1.200 | 2.666 | 0.003 | 0.781 |
| B4 Adaptive-RAG classifier depth (chosen per budget) | 0.375 | 0.983 | 0.087 | 0.189 | 2,495 | 36 | 3.354 | 0.750 | 2.596 | 0.003 | 0.867 |
| B5 confidence stop (chosen per budget) | 0.376 | 1.358 | 0.137 | 0.159 | 3,770 | 47 | 4.077 | 1.063 | 2.662 | 0.003 | 0.867 |
| B6 RouteLLM mf tier router (chosen per budget) | 0.368 | 0.667 | 0.087 | 0.221 | 1,301 | 24 | 2.667 | 0.475 | 0.746 | 0.003 | 0.851 |
| B7 FrugalGPT cascade (chosen per budget) | 0.358 | 0.667 | 0.087 | 0.215 | 2,335 | 34 | 4.295 | 0.624 | 1.065 | 0.001 | 0.641 |
| B8 classifier depth + RouteLLM tier (chosen per budget) | 0.375 | 0.983 | 0.087 | 0.189 | 2,495 | 36 | 3.354 | 0.750 | 2.596 | 0.003 | 0.867 |
| B9 ours, tier fixed to L | 0.382 | 1.230 | 0.141 | 0.171 | 2,527 | 43 | 3.826 | 0.828 | 2.254 | 0.020 | 1.000 |
| B9 ours, tier fixed to M | 0.335 | 1.326 | 0.161 | 0.144 | 2,542 | 45 | 3.964 | 0.826 | 2.056 | 0.032 | 0.000 |
| B9 ours, tier fixed to S | 0.233 | 1.189 | 0.146 | 0.106 | 2,339 | 43 | 3.687 | 0.572 | 1.610 | 0.000 | 0.000 |
| B10 ours, depth fixed to 1 with K = 5 | 0.368 | 0.667 | 0.087 | 0.221 | 1,301 | 24 | 2.667 | 0.475 | 0.746 | 0.003 | 0.851 |
| B11 random at matched cost | 0.301 | 1.571 | 0.174 | 0.117 | 3,882 | 54 | 4.454 | 1.008 | 2.359 | 0.001 | 0.245 |

## Routing: PGR, APGR and CPT

Weak and strong reference: our controller with the tier fixed to S and to L (B9). PGR per budget, APGR = mean, CPT = L share at the smallest budget reaching 50% / 80% of the gap. B12 is left out: it takes no budget, so its tier share does not change with the budget.

| method | APGR | PGR@0.5 | PGR@1 | PGR@2 | PGR@4 | PGR@8 | PGR@12 | CPT(50%) | CPT(80%) |
|---|---|---|---|---|---|---|---|---|---|
| Oracle | 2.24 | 1.48 | 2.38 | 2.44 | 2.50 | 2.34 | 2.30 | 0.13 | 0.13 |
| Ours (Stage 12 final) | 0.87 | 0.89 | 0.85 | 0.83 | 0.87 | 0.92 | 0.90 | 0.73 | 0.73 |
| B1 no retrieval (chosen per budget) | 0.29 | 0.92 | 0.91 | -0.02 | -0.02 | -0.03 | -0.04 | 0.86 | 0.86 |
| B2 single-step (chosen per budget) | 0.93 | 0.92 | 0.91 | 0.93 | 1.01 | 0.90 | 0.88 | 0.86 | 0.86 |
| B3 fixed 3-step (chosen per budget) | 0.91 | 0.92 | 0.91 | 0.93 | 0.62 | 1.04 | 1.02 | 0.86 | 0.86 |
| B4 Adaptive-RAG classifier depth (chosen per budget) | 0.95 | 0.92 | 0.91 | 0.96 | 0.90 | 1.01 | 0.98 | 0.86 | 0.86 |
| B5 confidence stop (chosen per budget) | 0.96 | 0.92 | 0.96 | 0.94 | 0.86 | 1.04 | 1.01 | 0.86 | 0.86 |
| B6 RouteLLM mf tier router (chosen per budget) | 0.91 | 0.92 | 0.91 | 0.83 | 1.01 | 0.90 | 0.88 | 0.86 | 0.86 |
| B7 FrugalGPT cascade (chosen per budget) | 0.83 | 0.62 | 0.88 | 0.72 | 1.01 | 0.90 | 0.88 | 0.00 | 0.95 |
| B8 classifier depth + RouteLLM tier (chosen per budget) | 0.95 | 0.92 | 0.91 | 0.96 | 0.90 | 1.01 | 0.98 | 0.86 | 0.86 |
| B9 ours, tier fixed to L | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| B9 ours, tier fixed to M | 0.67 | 0.62 | 0.66 | 0.71 | 0.70 | 0.66 | 0.66 | 0.00 | - |
| B9 ours, tier fixed to S | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - |
| B10 ours, depth fixed to 1 with K = 5 | 0.91 | 0.92 | 0.91 | 0.83 | 1.01 | 0.90 | 0.88 | 0.86 | 0.86 |
| B11 random at matched cost | 0.46 | 0.51 | 0.46 | 0.49 | 0.16 | 0.57 | 0.57 | 0.30 | - |

## E7: decision traces

30 traces of our controller (seed 0, budget 4 x c_ref): 10 easy, 10 hard, 10 failed, with each step's action probabilities, search queries, passages and answers: [stage14/traces.md](stage14/traces.md).

## Done-when check

- E1 all methods on all test sets and budgets: **yes**
- E2 per-budget policies and out-of-range budgets: **yes**
- E3 depth and tier by difficulty: **yes**
- E4 ablations: **yes**
- E5 in-domain vs unseen: **yes**
- E6 robustness: **prices yes; BM25 and 72B not run (lite profile)**
- E7 traces: **yes**
