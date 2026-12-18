"""Fock Frobenius errors, first-order check of Proposition 2 and signed density attribution on the
150 Legacy-8 molecules (archived A, B, T, D), plus a controlled lambda = 0 / 1 pair refitted on the
600 archived training molecules (small.json). No new electronic-structure calculation."""
import os, sys, json
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
QO2 = '/home/claude/code/QO2_XS'; sys.path.insert(0, QO2)
import numpy as np, pandas as pd
import qo2_model as qm, omni
from multiprocessing import Pool
EV = qm.EV

def load(row):
    i, z, r, _ = row
    with np.load(f'{QO2}/cache/{i}.npz') as f:
        d = dict(f)
    d.update(id=i, z=z, r=np.array(r), n=int(d['n']))
    return d

def feat(row):
    d = load(row); f, st = qm.featurize(d); f['id'] = d['id']; return f, st

def evaluate(f, models):
    n, e, M, Te, Kref = f['n'], f['e'], f['M'], f['Te'], f['K']
    out = []
    for name, (kind, c) in models.items():
        K = np.zeros_like(Te)
        if kind == 'two_build':
            F = np.diag(e); D = np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)])
        elif kind == 'legacy78':
            F, D = qm.legacy78(e, M[:26], n, c)
        else:
            F, D, K, H, _ = qm.predict(e, M, n, c, True)
        dF = F - Te
        dK = K - Kref
        de2 = (e[n:, None] - e[None, :n]) ** 2
        out.append(dict(id=f['id'], model=name, mae=np.mean(abs(dF)) * EV * 1000, fro=np.linalg.norm(dF) * EV * 1000,
                        fro_rel=np.linalg.norm(dF) / np.linalg.norm(Te), density=np.linalg.norm(D - f['D']),
                        fro_pred1=np.sqrt(2 * np.sum(de2 * dK[n:, :n] ** 2)) * EV * 1000 if kind == 'qo2' else np.nan,
                        dens_pred1=np.sqrt(8 * np.sum(dK[n:, :n] ** 2)) if kind == 'qo2' else np.nan))
    return out

def signed(f, c):
    n, e, M = f['n'], f['e'], f['M']
    F, D, K, H, _ = qm.predict(e, M, n, c, True)
    P = np.zeros_like(K); P[:n, :n] = np.eye(n); Q = np.eye(len(e)) - P
    terms = np.stack([c[2, k] * (Q @ M[k] @ P - P @ M[k] @ Q) for k in range(c.shape[1])])
    Phi = omni.density_xai(K, terms, n)
    DB = np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)])
    Delta = D - DB
    nrm = np.linalg.norm(Phi, axis=(1, 2))
    proj = np.einsum('kij,ij->k', Phi, Delta) / np.sum(Delta ** 2)
    return dict(id=f['id'], closure=float(np.abs(Phi.sum(0) - Delta).max()), norm_share=nrm / nrm.sum(), signed_share=proj,
                cancel=float(nrm.sum() / np.linalg.norm(Delta)))

if __name__ == '__main__':
    out = sys.argv[1]
    test = json.load(open(f'{QO2}/extra.json')); train = json.load(open(f'{QO2}/small.json'))
    with Pool(4) as p:
        TF = p.map(feat, test); TR = p.map(feat, train)
    w = np.load(f'{QO2}/qo2_weights.npz')
    st = [s for _, s in TR]
    c0 = qm.fit(st, ridge=1e-3, front=.1, lam=0.); c1 = qm.fit(st, ridge=1e-3, front=.1, lam=1.)
    models = {'two_build': ('two_build', None), 'legacy78': ('legacy78', w['legacy78']), 'omni44': ('qo2', w['omni44']),
              'qo2d': ('qo2', w['qo2d']), 'qo2': ('qo2', w['qo2']), 'qo2_600_lam0': ('qo2', c0), 'qo2_600_lam1': ('qo2', c1)}
    rows = [r for f, _ in TF for r in evaluate(f, models)]
    pd.DataFrame(rows).to_csv(f'{out}/frobenius_legacy8.csv', index=False)
    sg = [signed(f, w['qo2']) for f, _ in TF]
    np.savez(f'{out}/signed_legacy8.npz', ids=[s['id'] for s in sg], norm_share=np.array([s['norm_share'] for s in sg]),
             signed_share=np.array([s['signed_share'] for s in sg]), closure=[s['closure'] for s in sg], cancel=[s['cancel'] for s in sg])
    print('done', len(rows))
