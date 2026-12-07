#!/usr/bin/env bash
# ==============================================================================================
# Stage 6: Building the outcome cache
# Source: kaggle/run_stage6.sh (reference copy; the code that runs is the original)
# Role in this stage: Kaggle entry point: clone the jobs branch, run one round, zip the outputs.
# ==============================================================================================

# Stage 6 on Kaggle: one round, some shards, from the repo root:
#   bash kaggle/run_stage6.sh 1 "00 01 02"
# Job files come from the repo's stage6-jobs branch (scripts/publish_jobs.sh); needs
# Accelerator "GPU T4 x2" and Internet on. Writes /kaggle/working/stage6_r<N>_s<first>-<last>.zip.
# Long runs: use "Save Version -> Save & Run All" so the session survives without the browser.
set -euo pipefail
ROUND=${1:?round number 1, 2 or 3}
SHARDS=${2:?shard numbers, e.g. "00 01 02"}
read -r -a SH <<< "$SHARDS"
TAG=stage6_r${ROUND}_s${SH[0]}-${SH[-1]}
OUT=/kaggle/working/$TAG
SRC=/tmp/s6jobs
WORK=/tmp/s6run

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
git log --oneline -1
rm -rf "$SRC" "$WORK" "$OUT" "$OUT.zip"
git clone -q --depth 1 --single-branch --branch stage6-jobs "$(git remote get-url origin)" "$SRC"
(cd "$SRC" && git log --oneline -1)
mkdir -p "$WORK"
for s in "${SH[@]}"; do
  f=$SRC/kaggle/stage6/r${ROUND}/shard_${s}.jsonl.gz
  test -f "$f" || { echo "missing $f"; exit 1; }
  cat "$f" >> "$WORK/jobs.jsonl.gz"          # concatenated gzip members are one valid gzip stream
done
cp "$SRC/kaggle/stage6/r${ROUND}/meta.json" "$WORK/jobs.meta.json"
echo "round $ROUND, shards ${SH[*]}: $(zcat "$WORK/jobs.jsonl.gz" | wc -l) jobs"

bash kaggle/run_round.sh "$WORK/jobs.jsonl.gz" "$OUT"
(cd "$OUT" && zip -q -r "$OUT.zip" .)
ls -l "$OUT" "$OUT.zip"
echo "STAGE6 ROUND ${ROUND} SHARDS ${SH[*]} DONE"
