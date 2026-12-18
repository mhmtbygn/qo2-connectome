"""Timing and equivalence of the eigenbasis projection (four-index einsum versus batched matmul).

Uses the largest def2-SVP test reference available (or a named one) and one core.
usage: python qo2_timing.py [path_to_reference.npz]
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, time, glob
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import qo2_model as qm
from omni import dictionary

CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        files = glob.glob(str(CACHE / 'basis' / 'rhf_def2-svp' / 'test9_*.npz'))
        path = max(files, key=lambda f: np.load(f)['B'].shape[0])
    d = qm.load_ref(path)
    n = d['n']
    e, u = np.linalg.eigh(qm.sym(d['B']))
    t0 = time.perf_counter(); Md = dictionary(d['A'], d['B'], d['ids'], d['z'], d['r'], n); t1 = time.perf_counter()
    M_new = u.T @ Md @ u; t2 = time.perf_counter()
    M_old = np.einsum('ai,kab,bj->kij', u, Md, u); t3 = time.perf_counter()
    F, D = qm.predict(e, M_new, n, np.load(HERE / 'qo2_weights.npz')['qo2']); t4 = time.perf_counter()
    out = dict(file=os.path.basename(path), nao=int(len(e)), dictionary_s=t1 - t0, projection_matmul_s=t2 - t1,
               projection_einsum_s=t3 - t2, predict_s=t4 - t3, max_abs_diff=float(np.abs(M_new - M_old).max()))
    json.dump(out, open(HERE / 'qo2_results' / 'projection_timing.json', 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    main()
