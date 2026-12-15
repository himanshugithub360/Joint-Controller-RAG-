#!/bin/bash
# ====================================================================================================
# Stage 19: Twice the training data (post-freeze)
# Source: kaggle/stage19/drive.sh (reference copy; the code that runs is the original)
# Role in this stage: Runs the three Kaggle cache rounds end to end (push, poll, download, unpack) with the local sub-query searches in between, then builds the cache.
# ====================================================================================================

# Stage 19 outcome cache on Kaggle: rounds 19c1..19c3, run end to end (sessions of a round one after another).
#   bash kaggle/stage19/drive.sh <round to start at, default 1> > data/stage19/kaggle/drive.log 2>&1
# Before round r starts, its jobs must exist in kaggle/stage6/r19c<r>/ (s19_data.py round r).
set -uo pipefail
K=D:/anaconda3/Scripts/kaggle.exe
PY=D:/anaconda3/envs/budgetrag/python.exe
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
USER=himanshukumar9876
log() { echo "[$(date '+%H:%M:%S')] $*"; }
r=${1:-1}
cd "$REPO"
while [ "$r" -le 3 ]; do
  tag=19c$r
  bash scripts/publish_jobs.sh r$tag || { log "publish failed"; exit 1; }
  mapfile -t SESS < <(D:/anaconda3/python.exe -c "import json;[print(' '.join(s)) for s in json.load(open('kaggle/stage6/r$tag/estimate.json'))['sessions']]" | tr -d '\r')
  i=0
  for shards in "${SESS[@]}"; do
    read -r -a sh <<< "$shards"
    name=stage6_r${tag}_s${sh[0]}-${sh[-1]}
    id=$USER/budgetrag-s19-r$tag-$i
    (cd "$HERE" && D:/anaconda3/python.exe make_kernel.py $USER $tag "$shards" $i > /dev/null && \
       $K kernels push -p k_${tag}_$i --accelerator NvidiaTeslaT4) || { log "push failed"; exit 1; }
    log "round $r session $i ($shards) pushed: $id"
    sleep 60
    last=""
    while true; do
      st=$(cd "$HERE" && $K kernels status "$id" 2>&1 | tail -n 1 | tr -d '\r')
      [ "$st" != "$last" ] && log "  status: $st" && last=$st
      case "$st" in
        *COMPLETE*|*complete*) log "round $r session $i: $st"; break ;;
        *ERROR*|*error*|*CANCEL*|*cancel*) log "round $r session $i FAILED: $st"; exit 1 ;;
      esac
      sleep 300
    done
    out=$HERE/out_${tag}_$i
    rm -rf "$out"; mkdir -p "$out"
    (cd "$HERE" && $K kernels output "$id" -p "$out" > "$out.log" 2>&1) || { log "download failed"; cat "$out.log"; exit 1; }
    zip=$out/$name.zip
    [ -f "$zip" ] || { log "no $name.zip in output"; ls -la "$out"; exit 1; }
    dest=$REPO/data/stage19/work/r$r/$name
    rm -rf "$dest"; mkdir -p "$dest"
    (cd "$dest" && unzip -q "$zip") || { log "unzip failed"; exit 1; }
    log "round $r session $i: unpacked into $dest"
    i=$((i + 1))
  done
  if [ "$r" -lt 3 ]; then
    $PY -X utf8 scripts/s19_data.py round $((r + 1)) || { log "round $((r + 1)) jobs failed"; exit 1; }
  else
    $PY -X utf8 scripts/s19_data.py build || { log "build failed"; exit 1; }
  fi
  r=$((r + 1))
done
log "ALL ROUNDS DONE"
