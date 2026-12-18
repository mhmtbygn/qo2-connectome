"""Gap calibration learned on the development pool only (RHF/STO-3G).

Out-of-fold (OOF) gap errors come from five formula-grouped folds of the 3,921
development molecules, each fold predicted by QO2 refitted on the other four with the
frozen hyperparameters. Two calibrations are derived from the OOF errors alone:
  shift   gap' = gap - median(OOF signed error)
  affine  gap' = a + b gap          (least squares on OOF predictions)
Both are applied by equal and opposite spectral shifts of the occupied and virtual
sectors, so the predicted density is unchanged. Test sets are touched once, at the end.
usage: python qo2_calibration.py
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, pickle
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import qo2_model as qm

CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))
OUT = HERE / 'qo2_results' / 'calibration'
HP = dict(ridge=1e-3, front=0.1, lam=1.0)


def formula(z):
    return ''.join(f'{e}{z.count(e)}' for e in 'CNOFH' if z.count(e))


def shifted(F, D, n, delta_eV):
    """Open the gap by delta (eV): virtual sector up and occupied down by delta/2 each."""
    P = D / 2
    Q = np.eye(len(P)) - P
    d = delta_eV / qm.EV / 2
    return F + d * Q - d * P


def oof_one(job):
    path, c = job
    f = dict(np.load(path, allow_pickle=False)); n = int(f['n'])
    F, D = qm.predict(f['e'], f['M'], n, c)
    w = np.linalg.eigvalsh(F); t = np.linalg.eigvalsh(qm.sym(f['Te']))
    return (w[n] - w[n - 1]) * qm.EV, (t[n] - t[n - 1]) * qm.EV


def test_one(job):
    tag, i, path, c, cal = job
    f = dict(np.load(path, allow_pickle=False)); f['n'] = n = int(f['n'])
    F, D = qm.predict(f['e'], f['M'], n, c)
    out = []
    w = np.linalg.eigvalsh(F); g = (w[n] - w[n - 1]) * qm.EV
    for name, target in [('qo2', g), ('qo2_shift', g - cal['shift']), ('qo2_affine', cal['a'] + cal['b'] * g)]:
        Fc = shifted(F, D, n, target - g)
        m = qm.metrics(f, Fc, D)
        out.append(dict(set=tag, id=int(i), model=name, gap_err=m['gap'] - m['ref_gap'], gap_ae=abs(m['gap'] - m['ref_gap']),
                        fock=m['matrix'], density=m['density'], homo_err=m['homo_err'], lumo_err=m['lumo_err']))
    return out


def cluster_ci(delta, groups, rng, B=5000):
    g = pd.DataFrame(dict(d=delta, g=groups)).groupby('g').d.agg(['sum', 'count'])
    idx = rng.integers(len(g), size=(B, len(g)))
    boot = g['sum'].to_numpy()[idx].sum(1) / g['count'].to_numpy()[idx].sum(1)
    return np.quantile(boot, [.025, .975])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = pickle.load(open(CACHE / 'stats.pkl', 'rb'))
    man = json.load(open(HERE / 'qo2_manifest.json'))
    rows9 = {r[0]: r for r in pickle.load(open(CACHE / 'qm9_rows.pkl', 'rb'))}
    rows7 = {r[0]: r for r in pickle.load(open(CACHE / 'qm7_rows.pkl', 'rb'))}
    dev = np.array(man['dev'])
    groups = np.array([formula(rows9[i][1]) for i in dev])
    oof = np.zeros((len(dev), 2))
    with Pool(2) as pool:
        for k, (tr, va) in enumerate(GroupKFold(n_splits=5).split(dev, groups=groups)):
            c = qm.StatSum([stats[f'qm9_{i}'] for i in dev[tr]]).fit(**HP)
            res = pool.map(oof_one, [(str(CACHE / 'feat' / f'qm9_{i}.npz'), c) for i in dev[va]], chunksize=16)
            oof[va] = np.array(res)
    err = oof[:, 0] - oof[:, 1]
    b, a = np.polyfit(oof[:, 0], oof[:, 1], 1)
    cal = dict(shift=float(np.median(err)), a=float(a), b=float(b), oof_mae=float(np.mean(np.abs(err))),
               oof_bias=float(np.mean(err)), n=len(dev), folds=5, n_formulas=len(set(groups)))
    pd.DataFrame(dict(id=dev, formula=groups, gap_pred=oof[:, 0], gap_ref=oof[:, 1])).to_csv(OUT / 'oof_dev.csv', index=False)
    c = np.load(HERE / 'qo2_weights.npz')['qo2']
    jobs = [(t, i, str(CACHE / 'feat' / f"{'q7' if t == 'q7' else 'qm9'}_{i}.npz"), c, cal) for t in ['t8', 't9', 'q7'] for i in man[t]]
    with Pool(2) as pool:
        R = pd.DataFrame([r for rr in pool.map(test_one, jobs, chunksize=16) for r in rr])
    R['formula'] = [formula((rows7 if s == 'q7' else rows9)[i][1]) for s, i in zip(R.set, R.id)]
    R.to_csv(OUT / 'test_calibrated.csv.gz', index=False)
    S = R.groupby(['set', 'model']).agg(gap_mae=('gap_ae', 'mean'), gap_bias=('gap_err', 'mean'), fock=('fock', 'mean'),
                                       density=('density', 'mean')).reset_index()
    rng = np.random.default_rng(83); rows = []
    for s in ['t8', 't9', 'q7']:
        base = R[(R.set == s) & (R.model == 'qo2')].set_index('id')
        for m in ['qo2_shift', 'qo2_affine']:
            x = R[(R.set == s) & (R.model == m)].set_index('id').loc[base.index]
            for met in ['gap_ae', 'fock']:
                lo, hi = cluster_ci((x[met] - base[met]).to_numpy(), base.formula.to_numpy(), rng)
                rows.append(dict(set=s, model=m, metric=met, delta=(x[met] - base[met]).mean(), lo=lo, hi=hi))
    P = pd.DataFrame(rows)
    S.to_csv(OUT / 'summary.csv', index=False); P.to_csv(OUT / 'paired.csv', index=False)
    json.dump(cal, open(OUT / 'calibration.json', 'w'), indent=1)
    print(cal); print(S.to_string()); print(P.to_string())


if __name__ == '__main__':
    main()
