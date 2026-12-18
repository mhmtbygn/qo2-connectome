"""Physical self-consistency of the predictions on all 3,000 RHF/STO-3G test molecules.

For each molecule and model one Fock build G = F_HF[D_hat] (plus one more for the
one-step contraction estimate) gives the commutator, discrepancy, stationarity and
energy residuals, the Davis-Kahan bound and the contraction check of qo2_physics.
The exact-Hessian Newton step is computed for QO2 and the two-build input.
usage: python qo2_physical.py [--nproc 2] [--limit N]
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

CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))


def one(job):
    tag, i, path, newton = job
    try:
        f = dict(np.load(path, allow_pickle=False))
        n, e, u = int(f['n']), f['e'], f['u']
        w = np.load(HERE / 'qo2_weights.npz')
        mf, X, Y, n2, ids = qe.setup(str(f['z']), f['r'])
        assert n2 == n
        build = ph.Builder(mf, X, Y)
        Dref = u @ f['D'] @ u.T
        Eref = float(f['E'])
        preds = {'two_build': (np.diag(e), np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)]))}
        for name in ['omni44', 'qo2d', 'qo2']:
            preds[name] = qm.predict(e, f['M'], n, w[name])
        rows = []
        for name, (F, D) in preds.items():
            d, _, _ = ph.diagnostics(build, u @ F @ u.T, u @ D @ u.T, n, Eref, Dref,
                                     newton=newton and name in ('qo2', 'two_build'), mf=mf)
            rows.append(dict(set=tag, id=int(i), model=name, nao=len(e), **d))
        return rows, None
    except Exception as exc:
        return [], f'{tag} {i}: {exc}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nproc', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    man = json.load(open(HERE / 'qo2_manifest.json'))
    jobs = [(t, i, str(CACHE / 'feat' / f"{'q7' if t == 'q7' else 'qm9'}_{i}.npz"), k % 3 == 0)
            for t in ['t8', 't9', 'q7'] for k, i in enumerate(man[t])]  # Newton diagnostics on every third molecule
    if a.limit:
        jobs = jobs[::max(1, len(jobs) // a.limit)][:a.limit]
    rows, errs = [], []
    t0 = time.time()
    with Pool(a.nproc) as pool:
        for k, (r, e) in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
            rows += r
            if e:
                errs.append(e)
            if k % 250 == 0:
                print(k, len(jobs), round(time.time() - t0), flush=True)
    out = HERE / 'qo2_results'
    sfx = '_smoke' if a.limit else ''
    pd.DataFrame(rows).to_csv(out / f'physical_sto3g{sfx}.csv.gz', index=False)
    json.dump(errs, open(out / f'physical_sto3g_errors{sfx}.json', 'w'))
    print('done', len(rows), 'errors', len(errs), round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
