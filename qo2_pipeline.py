"""QO2 end-to-end analysis: selection, final fit, test evaluation, statistics, learning curves,
ablations, explanations, certificates. Reproduces qo2_results/ from the featurised references.

usage: python qo2_pipeline.py WORKDIR [--quick]
WORKDIR must contain refs/, feat/ and stats.pkl (from qo2_engine.py / qo2_featurize.py) and
qm9_rows.pkl, qm7_rows.pkl (from data reading, see run_qo2.sh). --quick uses 50 molecules per set.
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, pickle, time
from pathlib import Path
from itertools import product
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
from sklearn.model_selection import GroupShuffleSplit
import qo2_model as qm
import qo2_eval as qv

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('QO2_OUT', HERE / 'qo2_results'))


def formula(z):
    return ''.join(f'{e}{z.count(e)}' for e in 'CNOFH' if z.count(e))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m)
    adj[o] = np.minimum(1, np.maximum.accumulate(p[o] * (m - np.arange(m))))
    return adj


def cluster_boot(delta, groups, rng, B=5000):
    g = pd.DataFrame(dict(d=delta, g=groups)).groupby('g').d.agg(['sum', 'count', 'mean'])
    idx = rng.integers(len(g), size=(B, len(g)))
    boot = g['sum'].to_numpy()[idx].sum(1) / g['count'].to_numpy()[idx].sum(1)
    return np.quantile(boot, [.025, .975]), wilcoxon(g['mean']).pvalue, len(g)


def main(W, quick=False):
    W = Path(W); C = W
    OUT.mkdir(exist_ok=True)
    man = json.load(open(HERE / 'qo2_manifest.json'))
    if quick:
        man = {k: v[:50] if k != 'dev' else v[:400] for k, v in man.items()}
    stats = pickle.load(open(C / 'stats.pkl', 'rb'))
    rows9 = {r[0]: r for r in pickle.load(open(C / 'qm9_rows.pkl', 'rb'))}
    rows7 = {r[0]: r for r in pickle.load(open(C / 'qm7_rows.pkl', 'rb'))}
    zof = lambda s, i: (rows7 if s == 'q7' else rows9)[i][1]
    dev = man['dev']; groups = np.array([formula(rows9[i][1]) for i in dev])
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=123).split(dev, groups=groups))
    tr_ids = [dev[i] for i in tr]; va_ids = [dev[i] for i in va]
    old = np.load(HERE / 'results' / 'sector.npy').reshape(3, 26)
    w44 = np.load(HERE / 'omni_results' / 'weights.npz')['omni44']
    feat = lambda s, i: str(C / 'feat' / f"{'q7' if s == 'q7' else 'qm9'}_{i}.npz")
    # ---- selection on validation
    SS_tr = qm.StatSum([stats[f'qm9_{i}'] for i in tr_ids])
    grid = list(product([1e-4, 1e-3, 1e-2, 1e-1], [0, 0.1, 0.3, 1], [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]))
    grid += [g for g in product([1e-3, 1e-2], [0, 0.1, 0.3], [3, 10, 30, 100, 300])]
    models = {'two_build': ('two_build', None), 'legacy78': ('legacy78', old), 'omni44': ('qo2', w44)}
    for rho, phi, lam in grid:
        models[f'g_{rho}_{phi}_{lam}'] = ('qo2', SS_tr.fit(ridge=rho, front=phi, lam=lam))
    with Pool(2) as pool:
        outv = pool.map(qv.eval_models, [(feat('dev', i), models) for i in va_ids], chunksize=10)
    V = pd.DataFrame([m for _, ms in outv for m in ms]); V['gap_ae'] = (V.gap - V.ref_gap).abs()
    agg = V.groupby('model').agg(gap=('gap_ae', 'mean'), density=('density', 'mean'), fock=('matrix', 'mean'), core_share=('core_row_share', 'mean')).reset_index()
    L = agg.set_index('model').loc['legacy78']
    agg['score'] = agg.gap / L.gap + agg.density / L.density + agg.fock / L.fock; agg['v1score'] = agg.gap + 3 * agg.density
    agg.to_csv(OUT / 'validation_grid.csv', index=False)
    g = agg[agg.model.str.startswith('g_')].copy(); g[['rho', 'phi', 'lam']] = g.model.str.split('_', expand=True).iloc[:, 1:].astype(float)
    best = g.sort_values('score').iloc[0]; bestd = g[g.lam == 0].sort_values('v1score').iloc[0]
    HP = dict(ridge=best.rho, front=best.phi, lam=best.lam)
    print('selected', HP, 'QO2-D', dict(ridge=bestd.rho, front=bestd.phi), flush=True)
    # ---- final fit
    SS = qm.StatSum([stats[f'qm9_{i}'] for i in dev])
    qo2 = SS.fit(**HP); qo2d = SS.fit(ridge=bestd.rho, front=bestd.phi, lam=0)
    np.savez(OUT / 'qo2_weights.npz', qo2=qo2, qo2d=qo2d, omni44=w44, legacy78=old)
    allT = np.arange(44); drop = lambda s: np.setdiff1d(allT, list(s))
    small = [r[0] for r in json.load(open(HERE / 'small.json'))]
    M = {'two_build': ('two_build', None), 'legacy78': ('legacy78', old), 'omni44': ('qo2', w44), 'qo2': ('qo2', qo2), 'qo2d': ('qo2', qo2d),
         'abl_lam0': ('qo2', SS.fit(**{**HP, 'lam': 0})), 'abl_lam300': ('qo2', SS.fit(**{**HP, 'lam': 300})),
         'abl_phi0': ('qo2', SS.fit(**{**HP, 'front': 0})), 'abl_phi03': ('qo2', SS.fit(**{**HP, 'front': 0.3})),
         'abl_p26': ('qo2', SS.fit(terms=range(26), **HP)), 'abl_noreturn': ('qo2', SS.fit(terms=drop(range(26, 35)), **HP)),
         'abl_nodens': ('qo2', SS.fit(terms=drop([35, 36, 37, 38, 39, 40, 43]), **HP)), 'abl_nodist': ('qo2', SS.fit(terms=drop([41, 42]), **HP)),
         'abl_noelem': ('qo2', SS.fit(terms=drop(range(2, 12)), **HP)),
         'abl_spectral_only': ('qo2', SS.fit(sectors=(1, 1, 0), **HP)), 'abl_transport_only': ('qo2', SS.fit(sectors=(0, 0, 1), **HP)),
         'abl_v1recipe_dev': ('qo2', SS.fit(ridge=1e-2, front=0.3, lam=0))}
    sm = [i for i in small if f'qm9_{i}' in stats]
    if sm:
        M['abl_v1data'] = ('qo2', qm.StatSum([stats[f'qm9_{i}'] for i in sm]).fit(**HP))
    rng = np.random.default_rng(7)
    for n in [150, 300, 600, 1200, 2400]:
        if n > len(dev):
            continue
        for s_ in range(3):
            sub = [dev[k] for k in rng.permutation(len(dev))[:n]]
            M[f'lc_{n}_{s_}'] = ('qo2', qm.StatSum([stats[f'qm9_{i}'] for i in sub]).fit(**HP))
    jobs = [(s, i, feat(s, i)) for s in ['t8', 't9', 'q7', 'old8'] for i in man[s]]
    with Pool(2) as pool:
        outt = pool.map(qv.eval_models, [(p, M) for _, _, p in jobs], chunksize=10)
    tag = {p: (s, i) for s, i, p in jobs}
    R = pd.DataFrame([dict(set=tag[p][0], id=tag[p][1], **m) for p, ms in outt for m in ms])
    R['gap_ae'] = (R.gap - R.ref_gap).abs(); R['gap_err'] = R.gap - R.ref_gap
    R['formula'] = [formula(zof(s, i)) for s, i in zip(R.set, R.id)]
    R.to_csv(OUT / 'test_metrics.csv.gz', index=False)
    # ---- summaries and paired statistics
    MAIN = ['two_build', 'legacy78', 'omni44', 'qo2d', 'qo2']
    S = R[R.model.isin(MAIN)].groupby(['set', 'model']).agg(n=('id', 'size'), gap_mae=('gap_ae', 'mean'), density=('density', 'mean'), fock=('matrix', 'mean'),
                                                          angle=('max_angle', 'mean'), core=('core_row_share', 'mean')).reset_index()
    S.to_csv(OUT / 'summary_main.csv', index=False)
    rngb = np.random.default_rng(83); rows = []
    for s in ['t8', 't9', 'q7']:
        d = R[R.set == s]
        for base in ['legacy78', 'omni44']:
            a = d[d.model == 'qo2'].set_index('id'); b = d[d.model == base].set_index('id').loc[a.index]
            for met, col in [('gap', 'gap_ae'), ('density', 'density'), ('fock', 'matrix')]:
                (lo, hi), p, ng = cluster_boot((a[col] - b[col]).to_numpy(), a.formula.to_numpy(), rngb)
                rows.append(dict(set=s, baseline=base, metric=met, delta=(a[col] - b[col]).mean(), lo=lo, hi=hi, groups=ng, p=p, frac_better=((a[col] - b[col]) < 0).mean()))
    P = pd.DataFrame(rows); P['holm'] = holm(P.p); P.to_csv(OUT / 'paired_stats.csv', index=False)
    # ---- explanations and certificates for QO2
    with Pool(2) as pool:
        X = pool.map(qv.xai_one, [(p, qo2) for _, _, p in jobs], chunksize=10)
        CE = pool.map(qv.cert_one, [(p, qo2) for _, _, p in jobs], chunksize=10)
    pickle.dump(X, open(OUT / 'xai.pkl', 'wb'))
    CE = pd.DataFrame(CE); CE['set'] = [tag[p][0] for p in CE.path]; CE.to_csv(OUT / 'certificates.csv', index=False)
    print('done', len(R), 'rows;', int(CE.accepted.sum()), 'certificates accepted;', int(CE.violation.sum()), 'violations', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], quick='--quick' in sys.argv)
