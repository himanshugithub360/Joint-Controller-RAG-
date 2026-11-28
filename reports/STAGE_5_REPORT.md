# Stage 5 report (lite profile)

Cost model, price tables and budgets. Every cost below is computed from logged token counts (Stage 4, Kaggle T4) and one price file; amounts in micro-USD (1e-6 USD) unless marked.

## Price tables

**Primary: `configs/prices/primary_2026-11-29.yaml` (measured).** No public provider still lists the lite tiers (Qwen2.5 0.5B, 1.5B helper, 3B, 7B) together: Alibaba Cloud has retired Qwen2.5 pricing, and the size-band prices of Fireworks and Together give 0.5B, 1.5B and 3B one price. So the per-token price is measured: for each model, the GPU-seconds of every vLLM batch it ran in Stage 4 are regressed on the batch's input and output tokens (least squares, no intercept), and priced at 0.35 USD per T4 GPU-hour ([Google Cloud on-demand, us-central1](https://cloud.google.com/compute/gpus-pricing)). This keeps FrugalGPT's linear form, c = p_in n_in + p_out n_out.

| Model | Batches | GPU-ms / 1k in | GPU-ms / 1k out | R2 | USD / 1M in | USD / 1M out |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 38 | 37 | 1214 | 0.920 | 0.0036 | 0.1181 |
| Qwen2.5-1.5B-Instruct | 92 | 108 | 2454 | 0.964 | 0.0105 | 0.2386 |
| Qwen2.5-3B-Instruct | 38 | 188 | 3588 | 0.941 | 0.0182 | 0.3488 |
| Qwen2.5-7B-Instruct | 38 | 450 | 15303 | 0.881 | 0.0437 | 1.4878 |

An output token costs 20-34x an input token: prefill runs in parallel, decoding one token at a time. Batches of 256 prompts, greedy decoding, float16; the 7B model runs on both T4s (its GPU-seconds count both).

**Secondary: `configs/prices/secondary.yaml`** ([Fireworks serverless, by parameter count](https://docs.fireworks.ai/serverless/pricing), for E6): Qwen2.5-0.5B-Instruct 0.10, Qwen2.5-1.5B-Instruct 0.10, Qwen2.5-3B-Instruct 0.10, Qwen2.5-7B-Instruct 0.20, Qwen2.5-14B-Instruct 0.20, Qwen2.5-32B-Instruct 0.90, Qwen2.5-72B-Instruct 0.90 USD per 1M tokens, input and output alike.

**Retrieval:** one E5 query (encoding + exact search over 21M passages) takes 0.254 s amortised (Stage 2), priced at the same rate: 24.69 micro-USD per query in every USD view. It runs on the workstation CPU, so pricing it at the T4 rate is a stated simplification; FLOPs count LLM calls only.

## Every pilot call, costed

51,500 Stage 4 calls (validation and pilot groups, every model). Calls costed per view: token prices, measured T4 (USD) 51,500, token prices, Fireworks bands (USD) 51,500, GPU-seconds x rate (USD) 51,500, FLOPs 51,500 -> **all costed**.

Step costs follow the plan: a RETRIEVE step pays the sub-query (helper; none at the root, which searches the question), one retrieval and the tentative answer at the new node (helper). An ANSWER step pays one tier call. The root's tentative answer is paid once per episode, before the first action (it is part of the first observation).

Mean cost per step, pilot (500 training-pool questions, full tree):

| View | Start | RETRIEVE, depth 0 | RETRIEVE, depth 1 | RETRIEVE, depth 2 | ANSWER S | ANSWER M | ANSWER L | c_ref |
|---|---|---|---|---|---|---|---|---|
| token prices, measured T4 (USD) | 3.81 | 35.23 | 54.76 | 66.03 | 6.05 | 27.84 | 69.78 | 45.68 |
| token prices, Fireworks bands (USD) | 10.75 | 99.55 | 238.84 | 346.08 | 142.79 | 142.53 | 284.98 | 140.09 |
| GPU-seconds x rate (USD) | 1.61 | 35.90 | 55.81 | 67.09 | 6.11 | 28.00 | 70.37 | 44.61 |
| FLOPs | 3.31e+11 | 2.31e+12 | 6.6e+12 | 9.9e+12 | 1.4e+12 | 8.81e+12 | 2.17e+13 | 5.31e+12 |

Same costs relative to c_ref (how much the cost structure changes between views):

| View | Start | RETRIEVE d0 | RETRIEVE d1 | RETRIEVE d2 | ANSWER S | ANSWER M | ANSWER L |
|---|---|---|---|---|---|---|---|
| token prices, measured T4 (USD) | 0.08 | 0.77 | 1.20 | 1.45 | 0.13 | 0.61 | 1.53 |
| token prices, Fireworks bands (USD) | 0.08 | 0.71 | 1.70 | 2.47 | 1.02 | 1.02 | 2.03 |
| GPU-seconds x rate (USD) | 0.04 | 0.80 | 1.25 | 1.50 | 0.14 | 0.63 | 1.58 |
| FLOPs | 0.06 | 0.43 | 1.24 | 1.87 | 0.26 | 1.66 | 4.09 |

## c_ref and budgets

c_ref = mean cost over the pilot of one top-3 retrieval from the root (retrieval + tentative answer) plus one answer by tier M (Qwen/Qwen2.5-3B-Instruct): **45.68 micro-USD** (primary view).

Training budgets B_0 ~ U[0.5, 12] x c_ref; test grid {0.5, 1, 2, 4, 8, 12} x c_ref = 22.8, 45.7, 91.4, 182.7, 365.5, 548.2 micro-USD.

Checks against the pilot (primary view; a path = start, any retrieves, one answer):

| Path | Mean | Range | In c_ref |
|---|---|---|---|
| Cheapest: closed-book S answer | 5.06 | up to 12.63 | 0.11 |
| Cheapest that retrieves: top-3 + S | 40.06 | from 35.46 | 0.88 |
| Most expensive (per question, max over 15 nodes x 3 tiers) | 266.04 | p95 304.84, max 343.60 | 5.82 |

- Low end, 0.5 x c_ref = 22.84: affords the closed-book S answer for 100.0% of questions and rules out every retrieval for 100.0% -> **pass** (on the means: cheapest <= low budget < cheapest retrieval).
- High end, 12 x c_ref = 548.19: covers the most expensive path for 100.0% of questions -> **pass** (on the mean).

Note: test budgets 8, 12 x c_ref are at or above the most expensive path of every pilot question (7.5 x c_ref), so they never bind: there the controller is effectively unconstrained. The plan's rule only adjusts the endpoints when a check fails, so the grid is kept; they serve as the unconstrained reference points.

Same checks in the other views (budget multiples are of each view's own c_ref):

| View | c_ref | Cheapest / c_ref | Cheapest retrieval / c_ref | Most expensive / c_ref |
|---|---|---|---|---|
| token prices, measured T4 (USD) | 45.68 | 0.11 | 0.88 | 5.82 |
| token prices, Fireworks bands (USD) | 140.09 | 0.14 | 1.08 | 8.59 |
| GPU-seconds x rate (USD) | 44.61 | 0.04 | 0.84 | 6.15 |
| FLOPs | 5.31e+12 | 0.08 | 0.51 | 9.96 |

## Action-mask estimates (provisional)

The 95th percentile of each action's cost by step depth, on the pilot (primary view, in c_ref). Stage 6 refills this table on the whole training pool; these are the c-hat values the action mask uses.

| Action | Depth 0 | Depth 1 | Depth 2 | Depth 3 |
|---|---|---|---|---|
| RETRIEVE(3) | 0.84 | 1.35 | 1.65 | - |
| RETRIEVE(5) | 0.91 | 1.43 | 1.69 | - |
| ANSWER(L) | 0.39 | 1.17 | 1.90 | 2.37 |
| ANSWER(M) | 0.11 | 0.44 | 0.76 | 0.95 |
| ANSWER(S) | 0.07 | 0.10 | 0.18 | 0.22 |

## Done when

- Every logged pilot call costed three ways (plus the secondary prices): **yes**.
- The budget grid spans the cheapest to the most expensive path: **yes**.

Stage 5 is **done**.
