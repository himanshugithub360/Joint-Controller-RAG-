#!/usr/bin/env bash
# ====================================================================================================
# Stage 8: Features and the complexity classifier
# Source: kaggle/run_stage8.sh (reference copy; the code that runs is the original)
# Role in this stage: Kaggle job: trains Adaptive-RAG's classifier with its own script, then scores our questions.
# ====================================================================================================

# Stage 8 on Kaggle: train Adaptive-RAG's query-complexity classifier with its own script and its
# own released labels, then score every question of this project. From the repo root:
#   bash kaggle/run_stage8.sh
# Needs Accelerator "GPU T4 x2" and Internet on. Writes /kaggle/working/stage8_classifier.zip.
#
# Follows Adaptive-RAG classifier/run/run_large_train_xl.sh: t5-large, labels made with
# flan_t5_xl (binary_silver/train.json), lr 3e-5, max_seq_length 384, doc_stride 128, batch 32,
# one run per epoch count, each validated on silver/valid.json; the run with the best validation
# accuracy is kept. Differences (lite profile, recorded in the plan's departures):
#  - batch 32 is reached as 16 x 2 gradient-accumulation steps (t5-large + AdamW at batch 32 does
#    not fit a 15 GB T4); a run that still runs out of memory is retried as 8 x 4;
#  - epoch counts {15, 25, 35} instead of {15, 20, 25, 30, 35} (Kaggle GPU quota);
#  - --seed 42 (the original sets none); runs spread over the two T4s; the repository's extra
#    "predict" step on its own test questions is skipped.
set -euo pipefail
ARAG_COMMIT=0c88670af8707667eb5c1163151bb5ce61b14acb
LLM_NAME=${LLM_NAME:-flan_t5_xl}
ROOT=$(pwd)
OUT=/kaggle/working/stage8_classifier
WORK=/tmp/s8
ARAG=/tmp/arag
PY=/tmp/arag-env/bin/python

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
git log --oneline -1
rm -rf "$OUT" "$OUT.zip" "$WORK"
mkdir -p "$OUT/logs" "$WORK"
df -h /tmp | tail -1

if [ ! -x "$PY" ]; then
  pip install -q uv
  uv venv -q --python 3.10 /tmp/arag-env
  uv pip install -q --python "$PY" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu117 -r envs/adaptive-rag-classifier.txt
fi
"$PY" -c "import torch, transformers, accelerate; print('torch', torch.__version__, '| transformers', transformers.__version__, '| accelerate', accelerate.__version__, '| cuda', torch.cuda.is_available())"

if [ ! -d "$ARAG/.git" ]; then
  git clone -q https://github.com/starsuzi/Adaptive-RAG.git "$ARAG"
fi
(cd "$ARAG" && git checkout -q "$ARAG_COMMIT" && git log --oneline -1 && tar -xzf data.tar.gz ./classifier/data)
DATA=$ARAG/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd

run_epoch() {   # $1 = GPU, $2 = epochs
  local gpu=$1 ep=$2 dir=$WORK/ep$2
  mkdir -p "$dir/valid"
  local ok=0 bs ga
  for pair in "16 2" "8 4"; do
    read -r bs ga <<< "$pair"
    if (cd "$ARAG/classifier" && CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 "$PY" run_classifier.py \
        --model_name_or_path t5-large \
        --train_file "$DATA/$LLM_NAME/binary_silver/train.json" \
        --question_column question --answer_column answer \
        --learning_rate 3e-5 --max_seq_length 384 --doc_stride 128 \
        --per_device_train_batch_size "$bs" --gradient_accumulation_steps "$ga" --output_dir "$dir" --overwrite_cache \
        --train_column train --do_train --num_train_epochs "$ep" --seed 42) > "$WORK/train_ep$ep.log" 2>&1; then
      ok=1; echo "epochs $ep: trained with batch $bs x $ga  [$(date +%H:%M)]"; break
    fi
    grep -q "OutOfMemoryError" "$WORK/train_ep$ep.log" || break
    echo "epochs $ep: out of memory at batch $bs x $ga"
  done
  [ $ok = 1 ] || { echo "epochs $ep: training FAILED"; tail -40 "$WORK/train_ep$ep.log"; return 1; }
  (cd "$ARAG/classifier" && CUDA_VISIBLE_DEVICES=$gpu "$PY" run_classifier.py \
      --model_name_or_path "$dir" \
      --validation_file "$DATA/$LLM_NAME/silver/valid.json" \
      --question_column question --answer_column answer \
      --max_seq_length 384 --doc_stride 128 --per_device_eval_batch_size 100 \
      --output_dir "$dir/valid" --overwrite_cache --val_column validation --do_eval) > "$WORK/valid_ep$ep.log" 2>&1 \
    || { echo "epochs $ep: validation FAILED"; tail -40 "$WORK/valid_ep$ep.log"; return 1; }
  grep -E "Epoch [0-9]+ Loss" "$WORK/train_ep$ep.log" | tail -3 > "$OUT/logs/train_ep$ep.tail" || true
  cp "$dir/valid/final_eval_results.json" "$OUT/logs/valid_ep$ep.json"
  cp "$dir/valid/final_eval_results_perClass.json" "$OUT/logs/valid_ep${ep}_perClass.json"
  echo "epochs $ep (GPU $gpu): $(cat "$dir/valid/final_eval_results.json")  [$(date +%H:%M)]"
}
queue() { local gpu=$1; shift; for e in "$@"; do run_epoch "$gpu" "$e"; done; }

date
queue 0 35 & P0=$!
queue 1 15 25 & P1=$!
F=0; wait $P0 || F=1; wait $P1 || F=1
[ $F = 0 ] || { echo "STAGE8 CLASSIFIER FAILED"; exit 1; }

BEST=$("$PY" - "$OUT/logs" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
acc = {int(f.stem[len("valid_ep"):]): json.loads(f.read_text())["final_acc_score"]
       for f in d.glob("valid_ep*.json") if "perClass" not in f.stem}
best = max(sorted(acc), key=lambda e: acc[e])     # ties: fewest epochs
json.dump({"llm_labels": "flan_t5_xl", "valid_acc_by_epochs": acc, "best_epochs": best, "best_valid_acc": acc[best]},
          open(d.parent / "sweep.json", "w"), indent=2)
print(best)
PYEOF
)
echo "best: $BEST epochs"; cat "$OUT/sweep.json"

mkdir -p "$OUT/model"
cp "$WORK/ep$BEST"/*.json "$WORK/ep$BEST"/*.bin "$WORK/ep$BEST"/*.model "$OUT/model/" 2>/dev/null || true
ls -l "$OUT/model"
# our scoring (same as run_classifier's) on its validation set, to check it reproduces the accuracy, then on our questions
"$PY" kaggle/stage8_classify.py --model "$OUT/model" --valid "$DATA/$LLM_NAME/silver/valid.json" --out "$OUT/valid_probs.csv" \
  | tee "$OUT/logs/valid_rescored.txt"
"$PY" kaggle/stage8_classify.py --model "$OUT/model" --questions kaggle/stage8/questions.jsonl.gz --out "$OUT/question_probs.csv"
"$PY" -m pip freeze > "$OUT/logs/pip_freeze.txt" 2>/dev/null || uv pip freeze --python "$PY" > "$OUT/logs/pip_freeze.txt"

(cd /kaggle/working && zip -q -0 -r stage8_classifier.zip stage8_classifier)
ls -l "$OUT" "$OUT.zip"
date
echo "STAGE8 CLASSIFIER DONE"
