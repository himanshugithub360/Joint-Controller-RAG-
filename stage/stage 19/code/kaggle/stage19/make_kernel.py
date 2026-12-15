# ==================================================================================================
# Stage 19: Twice the training data (post-freeze)
# Source: kaggle/stage19/make_kernel.py (reference copy; the code that runs is the original)
# Role in this stage: Writes the Kaggle notebook and kernel metadata for one Stage 19 cache session.
# ==================================================================================================

"""Kaggle notebook + kernel-metadata.json for one Stage 19 cache session:
    python make_kernel.py <user> <round tag, e.g. 19c1> "<shards, e.g. 00 01>" <session index>  -> ./k_<tag>_<i>/"""
import json, sys, pathlib
user, tag, shards, i = (a.strip() for a in sys.argv[1:5])
shards = " ".join(shards.split())
sh = shards.split()
d = pathlib.Path(__file__).parent / f"k_{tag}_{i}"
d.mkdir(exist_ok=True)
cells = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv",
    "!git clone -q --depth 1 https://github.com/himanshugithub360/Joint-Controller-RAG-.git /tmp/repo",
    f"%cd /tmp/repo\n!bash kaggle/run_stage6.sh {tag} \"{shards}\"",
    f"!rm -rf /kaggle/working/stage6_r{tag}_s{sh[0]}-{sh[-1]} && ls -la /kaggle/working",
]
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(d / "run.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"{user}/budgetrag-s19-r{tag}-{i}", "title": f"budgetrag s19 r{tag} {i}", "code_file": "run.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(d)
