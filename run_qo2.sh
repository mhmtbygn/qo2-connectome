#!/bin/bash
# Reproduce the QO2 study from the two public archives.
# Put dsgdb9nsd.xyz.tar.bz2 (QM9) and qm7.mat (QM7) in ./upload, then: bash run_qo2.sh [WORKDIR]
# Python 3.12+ with: pip install -r requirements_qo2.txt   (about 2 h on two cores)
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORK=${1:-qo2_work}
python -m unittest test_omni test_qo2
python qo2_prepare.py upload "$WORK"          # parse archives, verify the sampling manifest
python qo2_run_refs.py "$WORK"                # 7,071 RHF/STO-3G references (~31 min)
python qo2_featurize.py "$WORK"               # dictionaries and sufficient statistics (~12 min)
python qo2_pipeline.py "$WORK"                # selection, fit, tests, statistics, explanations (~40 min)
cp qo2_results/qo2_weights.npz qo2_weights.npz
python qo2_scf.py "$WORK" "$WORK/scf_plan.json" qo2_results/scf_results.csv qo2_weights.npz   # SCF experiment (~25 min)
echo "done: results in qo2_results/"
