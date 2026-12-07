#!/usr/bin/env bash
# ====================================================================================================
# Stage 6: Building the outcome cache
# Source: scripts/publish_jobs.sh (reference copy; the code that runs is the original)
# Role in this stage: Publishes job files to the stage6-jobs branch so the Kaggle notebook can clone them.
# ====================================================================================================

# Publish kaggle/stage6/ (job files, gitignored on main) as the single commit of branch
# stage6-jobs, replacing what was there, so main stays small. Kaggle clones that branch.
# Optional arguments: only these job directories (e.g. `bash scripts/publish_jobs.sh r12c1`).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=$(pwd)/kaggle/stage6
TMP=$(mktemp -d)
git init -q "$TMP"
mkdir -p "$TMP/kaggle/stage6"
if [ $# -gt 0 ]; then
  for d in "$@"; do cp -r "$SRC/$d" "$TMP/kaggle/stage6/"; done
else
  cp -r "$SRC/." "$TMP/kaggle/stage6/"
fi
cd "$TMP"
git checkout -q -b stage6-jobs
git add -A
git -c user.name="$(git -C "$OLDPWD" config user.name)" -c user.email="$(git -C "$OLDPWD" config user.email)" \
  commit -q -m "Stage 6 job files ($(ls kaggle/stage6 | tr '\n' ' '))"
git push -q -f "$(git -C "$OLDPWD" remote get-url origin)" stage6-jobs
du -sh kaggle/stage6
echo "pushed $(git log --oneline -1) to branch stage6-jobs"
rm -rf "$TMP"
