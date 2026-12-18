#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest test_omni test_qo2 test_revision
if [[ ${1:-} != --stored ]]; then
 python cache_study.py
 python controls.py
 python transfer.py
 python qo2_check.py
fi
python summarize.py
python qo2_figures/fig7.py
