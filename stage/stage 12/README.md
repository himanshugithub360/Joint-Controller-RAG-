# Stage 12: Live fine-tuning

**Status: done** (commit 344385a) · Report: [reports/STAGE_12_REPORT.md](../../reports/STAGE_12_REPORT.md)

## Why this stage is needed

Everything up to Stage 11 trained on the cache. Even with a 99.2% faithful simulator, real retrieval and
real model calls could behave slightly differently, and the training questions are by now overused.
This stage closes that gap by fine-tuning briefly on **fresh questions with real model calls**, the set kept
aside since Stage 1 for exactly this purpose, and then chooses each seed's final checkpoint.

## Purpose

- Run the 500 held-back `live_ft` questions through real retrieval and real models.
- Fine-tune each seed with PPOLag on them at a lower learning rate, validating after each pass.
- Pick the final checkpoints `final_seed{0..4}.pt` by validation AUC; report each seed before and after.

## What was expected (done-when)

Final checkpoints are chosen by validation AUC (live).

## What was done and the outcome

- The 500 live_ft questions' full trees (15 nodes x 3 tiers) were run fresh: E5 search on the workstation, every LLM call on Kaggle in three rounds (22,500 calls).
- Each BC seed was fine-tuned with PPOLag on those questions: actor lr 3e-5, policy heads only, 8 passes of 1,500 episodes (500 questions x 3 budgets), validated after each.
- Final checkpoints chosen by validation AUC: **4 of 5 seeds keep a fine-tuned epoch; AUC 0.437 ± 0.002** against BC's 0.436 ± 0.003. **Pass.**
- The gains (-0.002 to +0.003 per seed) are about the size that picking the best of 8 noisy validation scores would give, so the test split (Stage 14) decides whether they are real.

## Departures from the plan

- **Live environment as a fresh cache**: greedy decoding makes every call deterministic, so running each live_ft question's full tree once gives exactly what live episodes would see, for about 2 GPU-hours. Calling the models inside the PPO loop would have needed ~4 Kaggle sessions per update.
- **Start from BC, not Stage 11** (Stage 11 carried no checkpoint forward); 8 short epochs instead of one pass; the final checkpoint may be BC itself.
- Validation stays on the Stage 6 cache, which Stage 7 matched to live runs at 99.2%.

## Files in `code/`

| File | Role |
|---|---|
| `scripts/s12_live.py` | Builds the live_ft trees with Stage 6's machinery, then fine-tunes each seed |
| `scripts/s12_report.py` | Before/after table, final checkpoints |
| `tests/test_live.py` | The live_ft tree is built in its own directories |

Also used (copied in their own stages): `scripts/s06_cache.py` and `scripts/publish_jobs.sh` (Stage 6), `controller/ppo_lag.py` (Stage 11).

## Feeds into

`final_seed{0..4}.pt` is "ours" in Stage 13's comparison and the controller evaluated on test in Stage 14.
