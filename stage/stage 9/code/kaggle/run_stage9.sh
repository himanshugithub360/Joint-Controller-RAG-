#!/usr/bin/env bash
# =======================================================================================
# Stage 9: Controller network and action masking
# Source: kaggle/run_stage9.sh (reference copy; the code that runs is the original)
# Role in this stage: Kaggle job: runs the controller tests on a GPU for the speed check.
# =======================================================================================

# Stage 9 on Kaggle: the controller unit tests on a GPU, for the plan's speed test (a forward pass of
# 4,096 observations under 5 ms). From the repo root: bash kaggle/run_stage9.sh
# Needs Accelerator "GPU T4 x2" (one GPU is used) and Internet on. Writes /kaggle/working/stage9_tests.txt.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
git log --oneline -1
pip install -q gymnasium hydra-core omegaconf 2>&1 | tail -1 || true
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
PYTHONPATH=src python -m pytest -q -s -p no:cacheprovider tests/test_controller.py 2>&1 | tee /kaggle/working/stage9_tests.txt
grep -q "passed" /kaggle/working/stage9_tests.txt && ! grep -qE "[0-9]+ (failed|skipped)" /kaggle/working/stage9_tests.txt \
  && echo "STAGE9 TESTS PASS" || { echo "STAGE9 TESTS FAILED OR SKIPPED"; exit 1; }
