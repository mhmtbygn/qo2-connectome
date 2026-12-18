#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-check}" in
  check)
    python -m pytest -q test*.py
    ;;
  references)
    : "${2:?Specify an absolute directory with QM9 and QM7 inputs}"
    python qo2_prepare.py "$2" ../cache
    python qo2_run_refs.py ../cache "${3:-4}"
    python replay_xs.py sto
    python rerun_basis.py "${3:-4}"
    python replay_xs.py def
    python -c 'from score_followup import refs; refs()'
    ;;
  validation)
    python physics_pilot.py
    python expand_dft.py
    python holdout_xs.py
    python validation_summary.py
    python get_qh.py
    python matched_phi.py
    python matched_qh.py
    python rotation_check.py
    python solver_xs.py screen
    python choose_solver.py
    python solver_xs.py held
    python score_followup.py
    ;;
  *) echo 'Options are check, references and validation' >&2; exit 2;;
esac
