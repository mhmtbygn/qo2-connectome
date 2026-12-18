"""SCF initial-guess experiment: cycles to convergence (RHF/STO-3G, conv_tol 1e-9, DIIS)
from standard PySCF guesses and from model densities built on the two cheap Fock builds.
A model guess costs two extra Fock builds (A and B) that are reported separately."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, time, json
from pathlib import Path
import numpy as np
import qo2_model as qm
import qo2_engine as qe

STD = ['minao', 'atom', 'huckel', 'vsap', '1e']


def run_one(args):
    tag, i, featpath, weights = args
    try:
        f = dict(np.load(featpath, allow_pickle=False))
        z = str(f['z']); r = f['r']; n = int(f['n'])
        Eref = float(f['E'])
        mf, X, Y, n2, ids = qe.setup(z, r)
        assert n2 == n
        A, B = qe.two_builds(mf, X, n)
        e, u = np.linalg.eigh(qm.sym(B))
        assert np.allclose(e, f['e'], atol=1e-8)
        guesses = {}
        for g in STD:
            guesses[g] = mf.get_init_guess(key=g)
        to_ao = lambda Db: X @ (u @ Db @ u.T) @ X
        guesses['twobuild'] = to_ao(np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)]))
        old = weights['legacy78']
        _, Dl = qm.legacy78(e, f['M'][:26], n, old)
        guesses['legacy78'] = to_ao(Dl)
        for name in ['omni44', 'qo2', 'qo2d']:
            _, Dm = qm.predict(e, f['M'], n, weights[name])
            guesses[name] = to_ao(Dm)
        rows = []
        for g, dm in guesses.items():
            Eg = float(mf.energy_tot(dm=dm))
            t0 = time.perf_counter()
            E = mf.kernel(dm0=dm)
            rows.append(dict(set=tag, id=int(i), guess=g, cycles=int(mf.cycles), converged=bool(mf.converged),
                             E_guess_err=Eg - Eref, E_final_err=float(E) - Eref, t=time.perf_counter() - t0,
                             nao=len(e), extra_builds=2 if g in ('twobuild', 'legacy78', 'omni44', 'qo2', 'qo2d') else 0))
        return rows
    except Exception as exc:
        return [dict(set=tag, id=int(i), guess='ERROR', error=str(exc))]


if __name__ == '__main__':
    from multiprocessing import Pool
    import pandas as pd
    W = Path(sys.argv[1]); plan = json.load(open(sys.argv[2])); out = sys.argv[3]
    wz = np.load(sys.argv[4]); weights = {k: wz[k] for k in wz.files}
    jobs = [(tag, i, str(W / 'feat' / f"{'q7' if tag == 'q7' else 'qm9'}_{i}.npz"), weights) for tag, ids in plan.items() for i in ids]
    rows = []
    with Pool(2) as p:
        for k, res in enumerate(p.imap_unordered(run_one, jobs, chunksize=2)):
            rows.extend(res)
            if k % 100 == 0:
                print(k, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('done', len(rows))
