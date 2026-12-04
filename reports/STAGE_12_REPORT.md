# Stage 12 report: live fine-tuning

## Setup

- Live episodes on the 500 live_ft questions (never cached or trained on before): every question's full tree (15 nodes x 3 answer tiers) was run fresh, E5 search on the workstation and every LLM call on Kaggle in three rounds (3.21 GPU-h summed over calls, three T4 x2 sessions), into its own store and cache (`data/stage12/`). Greedy decoding makes each call deterministic, so every live episode on these questions is an exact lookup in that cache and the fine-tuning runs on CPU; the Stage 7 gate measured 99.2% identical answers between re-run and cached calls.
- Fine-tuning: OmniSafe PPOLag through the Stage 11 adapter, starting from each seed's BC checkpoint (Stage 11 kept none of its PPO checkpoints), policy heads only, actor lr 3e-05 (one tenth of Stage 11), beta 0.8, entropy 0.001, 8 epochs x 4096 steps (~one pass over 500 questions x 3 budgets per epoch), budgets B_0 ~ U[0.5, 12] x c_ref.
- Validation after every epoch on `val` (500 questions, 6 test budgets, greedy) from the Stage 6 cache, which the Stage 7 gate showed matches live runs; the final checkpoint is BC or the best fine-tuned epoch, whichever has the higher validation AUC.

## The live_ft tree next to validation

| Split | Best node F1 S / M / L | Any tier, any node |
|---|---|---|
| live_ft (live) | 48.5 / 67.4 / 69.4 | 75.0 |
| val (cache) | 50.5 / 63.4 / 66.8 | 74.8 |

Oracle AUC: live_ft 0.652, val 0.643.

## Before / after

| Seed | Val AUC before (BC) | Val AUC after | Gain | Best epoch | live_ft AUC before | live_ft AUC after | Train spend / B_0 | lambda | Final |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.4348 | 0.4365 | +0.0017 | 3 | 0.4470 | 0.4489 | 0.513 | 0.000 | fine-tuned |
| 1 | 0.4376 | 0.4353 | -0.0024 | 3 | 0.4577 | 0.4567 | 0.522 | 0.000 | BC |
| 2 | 0.4354 | 0.4381 | +0.0027 | 4 | 0.4499 | 0.4509 | 0.496 | 0.000 | fine-tuned |
| 3 | 0.4388 | 0.4391 | +0.0002 | 8 | 0.4474 | 0.4498 | 0.482 | 0.000 | fine-tuned |
| 4 | 0.4316 | 0.4335 | +0.0019 | 1 | 0.4434 | 0.4466 | 0.491 | 0.000 | fine-tuned |
| mean | 0.4357 | 0.4365 | +0.0008 | | 0.4491 | 0.4506 | | | 0.4370 ± 0.0022 |

live_ft AUC: greedy episodes on the fine-tuning questions themselves at the 6 test budgets (in sample).

Validation AUC after each epoch (epoch 0 = BC):

- seed 0: 0: 0.4348, 1: 0.4347, 2: 0.4361, 3: 0.4365, 4: 0.4349, 5: 0.4357, 6: 0.4331, 7: 0.4344, 8: 0.4317
- seed 1: 0: 0.4376, 1: 0.4341, 2: 0.4344, 3: 0.4353, 4: 0.4334, 5: 0.4334, 6: 0.4306, 7: 0.4305, 8: 0.4302
- seed 2: 0: 0.4354, 1: 0.4360, 2: 0.4361, 3: 0.4363, 4: 0.4381, 5: 0.4366, 6: 0.4346, 7: 0.4339, 8: 0.4323
- seed 3: 0: 0.4388, 1: 0.4373, 2: 0.4375, 3: 0.4376, 4: 0.4384, 5: 0.4383, 6: 0.4383, 7: 0.4386, 8: 0.4391
- seed 4: 0: 0.4316, 1: 0.4335, 2: 0.4331, 3: 0.4330, 4: 0.4311, 5: 0.4329, 6: 0.4301, 7: 0.4308, 8: 0.4317

## Outcome

The best fine-tuned epoch beats BC on validation on 4 of 5 seeds, so those seeds' final checkpoints are fine-tuned and the others keep BC: final validation AUC 0.4370 ± 0.0022 against BC's 0.4357 ± 0.0028.

The gains are small and not clearly real: -0.0024 to +0.0027 per seed, each the best of 8 validation scores whose seed-to-seed spread is about ±0.003, so choosing the maximum alone would produce gains of this size. Validation falls back after epoch ~4 (epoch 8 vs BC: -0.0027 on average) while training spend creeps up, as in Stage 11. The cache was already faithful (the live_ft tree's F1 profile matches validation's, and the Stage 7 gate reproduced 99.2% of answers), so live episodes add nothing the simulator lacked; the test split (Stage 14) gives the unbiased comparison of BC and these final checkpoints.

## Done-when

- [x] final checkpoints chosen by validation AUC (`reports/stage12/final_seed{0..4}.pt`)

Outputs: reports/stage12/ (summary.json, live_cache.json, final_seed{0..4}.pt); the live_ft cache, store, Kaggle outputs and runs in data/stage12/ (not in git).
