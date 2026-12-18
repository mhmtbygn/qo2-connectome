"""Matched larger-basis study: fresh references, basis-specific refit, evaluation.

usage (from this folder):
  python qo2_basis.py plan  --basis def2-svp [--xc RHF] [--ntrain 600] [--ntest 200]
  python qo2_basis.py refs  --basis def2-svp [--xc RHF] [--nproc 2]
  python qo2_basis.py fit   --basis def2-svp [--xc RHF]
  python qo2_basis.py eval  --basis def2-svp [--xc RHF] [--nproc 2]

Molecules: a seeded random subset of the development pool (training) and of the
QM9-8 and QM9-9 test pools (testing), all from qo2_manifest.json. Coefficients are
refitted for each basis; nothing is transferred from RHF/STO-3G. Hyperparameters are
chosen on a formula-grouped validation split of the training molecules only.
All paths are relative to this folder (cache: ../cache unless QO2_CACHE is set).
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, time, argparse, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))
RES = HERE / 'qo2_results' / 'basis'
SEED = 20261216


def tagdir(basis, xc):
    return CACHE / 'basis' / f"{xc.lower()}_{basis.replace('(', '').replace(')', '').replace('*', 's')}"


def rows_by_id():
    return {r[0]: r for r in pickle.load(open(CACHE / 'qm9_rows.pkl', 'rb'))}


def make_plan(ntrain, ntest):
    man = json.load(open(HERE / 'qo2_manifest.json'))
    rng = np.random.default_rng(SEED)
    train = sorted(rng.choice(man['dev'], ntrain, replace=False).tolist())
    t8 = sorted(rng.choice(man['t8'], ntest // 2, replace=False).tolist())
    t9 = sorted(rng.choice(man['t9'], ntest - ntest // 2, replace=False).tolist())
    return dict(seed=SEED, train=train, test8=t8, test9=t9)


def make_mf(z, r, basis, xc):
    import qo2_engine as qe
    mf, X, Y, n, ids = qe.setup(z, r, basis)
    if xc != 'RHF':
        from pyscf import dft
        m = mf.mol
        mf = dft.RKS(m); mf.xc = xc; mf.grids.level = 3
        mf.conv_tol = 1e-9; mf.chkfile = None
    mf.max_memory = 4000
    return mf, X, Y, n, ids


def reference(job):
    """job = (tag, id, z, r, basis, xc, outdir) -> writes outdir/tag_id.npz"""
    tag, i, z, r, basis, xc, out = job
    path = Path(out) / f'{tag}_{i}.npz'
    if path.exists():
        return str(path), 'cached'
    try:
        import qo2_engine as qe
        t0 = time.perf_counter()
        mf, X, Y, n, ids = make_mf(z, r, basis, xc)
        A, B = qe.two_builds(mf, X, n)
        t1 = time.perf_counter()
        E = mf.kernel()
        t2 = time.perf_counter()
        D = mf.make_rdm1()
        T = X @ mf.get_fock(dm=D) @ X
        np.savez(path, A=A, B=B, T=T, D=Y @ D @ Y, n=n, ids=ids, E=E, k=mf.cycles,
                 ok=mf.converged, t=t2 - t1, t_builds=t1 - t0, z=z, r=np.asarray(r, float),
                 basis=basis, xc=xc)
        return str(path), 'ok' if mf.converged else 'unconverged'
    except Exception as exc:
        return str(path), f'error: {exc}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['plan', 'refs', 'fit', 'eval'])
    p.add_argument('--basis', default='def2-svp')
    p.add_argument('--xc', default='RHF')
    p.add_argument('--ntrain', type=int, default=600)
    p.add_argument('--ntest', type=int, default=200)
    p.add_argument('--nproc', type=int, default=2)
    p.add_argument('--limit', type=int, default=0, help='first N test molecules only (smoke test)')
    a = p.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    plan_file = RES / 'basis_plan.json'
    if a.stage == 'plan':
        plan = make_plan(a.ntrain, a.ntest)
        if plan_file.exists():
            assert json.load(open(plan_file)) == plan, 'plan file differs from the seeded plan'
        json.dump(plan, open(plan_file, 'w'))
        print({k: len(v) if isinstance(v, list) else v for k, v in plan.items()})
        return
    plan = json.load(open(plan_file))
    assert plan == make_plan(len(plan['train']), len(plan['test8']) + len(plan['test9']))
    out = tagdir(a.basis, a.xc); out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'refs':
        rows = rows_by_id()
        jobs = [(tag, i, rows[i][1], rows[i][2], a.basis, a.xc, str(out))
                for tag in ['train', 'test8', 'test9'] for i in plan[tag]]
        jobs.sort(key=lambda j: -len(j[2]))  # largest first for load balance
        t = time.time(); status = []
        with Pool(a.nproc) as pool:
            for k, res in enumerate(pool.imap_unordered(reference, jobs)):
                status.append(res)
                if k % 50 == 0:
                    print(k, len(jobs), round(time.time() - t), flush=True)
        json.dump(status, open(out / 'status.json', 'w'))
        from collections import Counter
        print(Counter(s.split(':')[0] for _, s in status), round(time.time() - t), 's')
        return
    import qo2_basis_eval as be
    if a.stage == 'fit':
        be.fit_stage(plan, out, a.basis, a.xc)
    else:
        be.eval_stage(plan, out, a.basis, a.xc, a.nproc, a.limit)


if __name__ == '__main__':
    main()
