# Stage 16: Packaging, release and thesis writing

**Status: not started** · No code yet

## Why this stage is needed

A thesis result should be checkable by someone else. This stage makes the repository rerunnable from a
fresh clone, releases the artefacts that licences allow, and writes the thesis chapters from the stage
reports, so the written thesis and the code tell the same story.

## Purpose

- Code release: a clean repository, pinned third-party code, a README with one command per stage and its run time.
- Licences: every reused repository, dataset and model listed in `THIRD_PARTY.md`; the cache released only if licences allow, otherwise the script that rebuilds it.
- Artefacts: controller checkpoints (5 seeds), configs, price tables, evaluation CSVs.
- Thesis chapters built from the stage reports: methodology (Stages 4–12), experimental setup (Stages 1–3, 13–14), results (Stage 15), threats to validity, appendix.

## What is expected (done-when)

A fresh clone reproduces one main table cell (for example NQ, budget 2 x c_ref, seed 0) from the released checkpoint, and the supervisor has reviewed the draft.

## Outcome

Not run yet. The per-stage folders in `stage/` (this documentation) are a first step towards it.
