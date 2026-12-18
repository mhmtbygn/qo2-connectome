#!/usr/bin/env bash
# One-command reproduction of the ULTIMATE revision.
#   bash run_ultimate.sh            full run (needs the cached STO-3G features or the raw archives)
#   bash run_ultimate.sh --stored   tests, number recomputation and audit from the stored result files only
# Paths are relative to this folder. The reference cache is ../cache unless QO2_CACHE is set.
# Seeds: split 123, test samples 20261215, def2-SVP samples 20261216, bootstraps 83/2026/7.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
mkdir -p logs
python -m unittest test_omni test_qo2 test_revision test_final test_ultimate 2>&1 | tee logs/unit_tests.log
if [[ ${1:-} != --stored ]]; then
  # STO-3G study (requires the featurised references; see run_qo2.sh for regenerating them from QM9/QM7)
  python qo2_gapattr.py      2>&1 | tee logs/gapattr.log
  python qo2_reliability.py  2>&1 | tee logs/reliability.log
  python qo2_calibration.py  2>&1 | tee logs/calibration.log
  python qo2_chem.py         2>&1 | tee logs/chemistry.log
  python qo2_solver.py       2>&1 | tee logs/solver_sto3g.log
  python qo2_physical.py     2>&1 | tee logs/physical_sto3g.log
  # RHF/def2-SVP study: seeded plan, fresh references, refit, evaluation
  python qo2_basis.py plan --basis def2-svp
  python qo2_basis.py refs --basis def2-svp 2>&1 | tee logs/basis_refs.log
  python qo2_basis.py fit  --basis def2-svp 2>&1 | tee logs/basis_fit.log
  python qo2_basis.py eval --basis def2-svp 2>&1 | tee logs/basis_eval.log
  python qo2_timing.py       2>&1 | tee logs/timing.log
  python qo2_figures/fig8.py 2>&1 | tee logs/fig8.log
fi
python qo2_numbers.py > logs/numbers.log
# audit the bundled text export; pass the .docx instead to audit the Word file itself
