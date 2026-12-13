# =====================================================================
# Stage 15: Statistics, figures and tables
# Source: Makefile (reference copy; the code that runs is the original)
# Role in this stage: make data / tables / figures / report / all.
# =====================================================================

# Stage 15: rebuild every thesis table, figure and the Stage 15 report from reports/stage15/data/.
# Windows without make: python scripts/s15_stats.py all
PY ?= python

.PHONY: data tables figures report all
data:     ; $(PY) scripts/s15_stats.py data
tables:   ; $(PY) scripts/s15_stats.py tables
figures:  ; $(PY) scripts/s15_stats.py figures
report:   ; $(PY) scripts/s15_stats.py report
all:      ; $(PY) scripts/s15_stats.py all
