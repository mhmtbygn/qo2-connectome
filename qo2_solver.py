"""Instrumented DIIS comparison at RHF/STO-3G on the 1,000-molecule SCF plan.

Five protocols of qo2_physics.solver_variants (MINAO, Guess, Insert, Gated insert,
Blend) are run with one CDIIS implementation; every Fock build and the wall time of
the model are counted. usage: python qo2_solver.py [--nproc 2]
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, time, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from multiprocessing import Pool
import numpy as np
import pandas as pd
import qo2_model as qm
import qo2_engine as qe
import qo2_physics as ph
from omni import dictionary

CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))


def one(job):
    tag, i, path = job
    try:
        f = dict(np.load(path, allow_pickle=False))
        n = int(f['n'])
        c = np.load(HERE / 'qo2_weights.npz')['qo2']
        mf, X, Y, n2, ids = qe.setup(str(f['z']), f['r'])
        assert n2 == n
        A, B = qe.two_builds(mf, X, n)
        t0 = time.perf_counter()
        e, u = np.linalg.eigh(qm.sym(B))
        M = u.T @ dictionary(A, B, ids, str(f['z']), f['r'], n) @ u
        F, D = qm.predict(e, M, n, c)
        t_model = time.perf_counter() - t0
        build = ph.Builder(mf, X, Y)
        build(D)  # warm-up
        build.calls = 0; build.t = 0.0
        D0 = Y @ mf.get_init_guess(key='minao') @ Y
        sv = ph.solver_variants(build, n, D0, A, B, u @ D @ u.T, u @ F @ u.T, t_model, float(f['E']))
        return [dict(set=tag, id=int(i), variant=k, nao=len(e), t_model=t_model, t_build=build.t / max(build.calls, 1), **v)
                for k, v in sv.items()], None
    except Exception as exc:
        return [], f'{tag} {i}: {exc}'


def main():
    p = argparse.ArgumentParser(); p.add_argument('--nproc', type=int, default=2); a = p.parse_args()
    plan = json.load(open(HERE / 'qo2_results' / 'scf_plan.json'))
    jobs = [(t, i, str(CACHE / 'feat' / f"{'q7' if t == 'q7' else 'qm9'}_{i}.npz")) for t, ids in plan.items() for i in ids]
    rows, errs = [], []
    t0 = time.time()
    with Pool(a.nproc) as pool:
        for r, e in pool.imap_unordered(one, jobs, chunksize=4):
            rows += r
            if e:
                errs.append(e)
    R = pd.DataFrame(rows)
    out = HERE / 'qo2_results'
    R.to_csv(out / 'solver_sto3g.csv', index=False)
    json.dump(errs, open(out / 'solver_sto3g_errors.json', 'w'))
    print(R.groupby('variant')[['builds', 'wall', 'conv', 'accepted']].mean())
    print('done', R.id.nunique(), 'molecules', len(errs), 'errors', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
