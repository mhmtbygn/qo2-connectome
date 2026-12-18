"""Identifiability and stability of the QO2 motif coefficients (RHF/STO-3G, 3,921 development molecules).

1. Spectrum of each normalised normal-equation matrix (occupied, virtual, generator):
   singular values, numerical rank, condition number and null-space loadings.
2. Formula-grouped bootstrap of the coefficients (1,000 resamples of formulas).
3. Stability of term-level and group-level first-order attributions on 300 test molecules.
4. Sensitivity to an equivalent reparameterisation (within-group orthonormalisation)
   and to removal of the near-null directions.
usage: python qo2_reliability.py
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, pickle
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import qo2_model as qm

CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))
OUT = HERE / 'qo2_results' / 'reliability'
HP = dict(ridge=1e-3, front=0.1, lam=1.0)
GROUP_OF = np.empty(44, dtype=object)
for g, rg in qm.GROUPS.items():
    for k in rg:
        GROUP_OF[k] = g
GROUPS = list(qm.GROUPS)


def formula(z):
    return ''.join(f'{e}{z.count(e)}' for e in 'CNOFH' if z.count(e))


def normal_matrices(S, front, lam):
    """The three normalised Gram matrices exactly as solved in StatSum.fit (before ridge)."""
    out = {}
    for j, name in enumerate(['occ', 'vir', 'gen']):
        if name == 'gen':
            G = S.S['gen_G0'] + lam * S.S['gen_G1']
        else:
            G = S.S[name + '_G'] + front * S.FG[j]
        sc = np.sqrt(np.maximum(np.diag(G), 1e-18))
        out[name] = G / sc[:, None] / sc
    return out


def fit_transformed(S, T, ridge, front, lam):
    """Fit in reparameterised terms M'_k = sum_j T_kj M_j using only the statistics."""
    c = np.zeros((3, 44))
    for j, name in enumerate(['occ', 'vir', 'gen']):
        if name == 'gen':
            G = S.S['gen_G0'] + lam * S.S['gen_G1']; b = S.S['gen_b0'] + lam * S.S['gen_b1']
        else:
            G = S.S[name + '_G'] + front * S.FG[j]; b = S.S[name + '_b'] + front * S.Fb[j]
        G2 = T @ G @ T.T; b2 = T @ b
        sc = np.sqrt(np.maximum(np.diag(G2), 1e-18))
        cp = np.linalg.solve(G2 / sc[:, None] / sc + ridge * np.eye(44), b2 / sc) / sc
        c[j] = T.T @ cp  # coefficients on the original terms
    return c


def first_order(c, f):
    """First-order (t -> 0) attributions: gap and density change per term."""
    n, M = f['n'], f['M']
    gap = (c[1] * M[:, n, n] - c[0] * M[:, n - 1, n - 1]) * qm.EV
    D0 = np.zeros(len(f['e'])); D0[:n] = 2
    dens = np.array([np.linalg.norm(c[2, k] * (M[k, n:, :n] * (D0[None, :n] - 0))) for k in range(44)]) * np.sqrt(2)
    return gap, dens


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = pickle.load(open(CACHE / 'stats.pkl', 'rb'))
    man = json.load(open(HERE / 'qo2_manifest.json'))
    rows9 = {r[0]: r for r in pickle.load(open(CACHE / 'qm9_rows.pkl', 'rb'))}
    dev = man['dev']
    S = qm.StatSum([stats[f'qm9_{i}'] for i in dev])
    c0 = S.fit(**HP)
    w = np.load(HERE / 'qo2_weights.npz')['qo2']
    assert np.allclose(c0, w), 'refit differs from frozen QO2 coefficients'
    # ---- 1. spectrum, rank, null space
    spec, null = [], []
    for name, Gn in normal_matrices(S, HP['front'], HP['lam']).items():
        ev, V = np.linalg.eigh(Gn)
        sv = np.sqrt(np.clip(ev, 0, None))[::-1]; V = V[:, ::-1]
        rel = sv / sv[0]
        for thr in [1e-7, 1e-5, 1e-3]:
            r = int(np.sum(rel > thr))
            spec.append(dict(sector=name, threshold=thr, rank=r, cond_retained=sv[0] / sv[r - 1]))
        spec.append(dict(sector=name, threshold=0, rank=44, cond_retained=sv[0] / max(sv[-1], 1e-300),
                         cond_with_ridge=(sv[0] ** 2 + HP['ridge']) / (sv[-1] ** 2 + HP['ridge'])))
        pd.DataFrame(dict(index=np.arange(1, 45), singular=sv, relative=rel)).to_csv(OUT / f'singular_{name}.csv', index=False)
        for k in range(1, 7):  # six smallest directions
            v = V[:, -k]
            top = np.argsort(-np.abs(v))[:6]
            null.append(dict(sector=name, rank_from_end=k, relative_sv=rel[-k],
                             terms='; '.join(f'{t + 1}:{v[t]:+.2f}' for t in top),
                             groups='; '.join(sorted(set(GROUP_OF[t] for t in top if abs(v[t]) > 0.15)))))
    pd.DataFrame(spec).to_csv(OUT / 'rank_condition.csv', index=False)
    pd.DataFrame(null).to_csv(OUT / 'null_space.csv', index=False)
    # ---- 2. formula-grouped bootstrap
    forms = np.array([formula(rows9[i][1]) for i in dev])
    uf, inv = np.unique(forms, return_inverse=True)
    keys = [k for k in stats[f'qm9_{dev[0]}'] if not k.startswith('front')]
    agg = {k: np.zeros((len(uf),) + stats[f'qm9_{dev[0]}'][k].shape) for k in keys}
    FX = np.zeros((len(uf), 2, 44, 44)); Fy = np.zeros((len(uf), 2, 44)); cnt = np.bincount(inv)
    for i, g in zip(dev, inv):
        s = stats[f'qm9_{i}']
        for k in keys:
            agg[k][g] += s[k]
        for j in range(2):
            FX[g, j] += np.outer(s['front_X'][j], s['front_X'][j]); Fy[g, j] += s['front_X'][j] * s['front_y'][j]
    rng = np.random.default_rng(2026)
    B = 1000
    boots = np.zeros((B, 3, 44))
    Sb = qm.StatSum([stats[f'qm9_{dev[0]}']])
    for b in range(B):
        wts = np.bincount(rng.integers(len(uf), size=len(uf)), minlength=len(uf)).astype(float)
        m = wts @ cnt
        Sb.S = {k: np.tensordot(wts, agg[k], 1) / m for k in keys}
        Sb.FG = [np.tensordot(wts, FX[:, j], 1) / m for j in range(2)]
        Sb.Fb = [np.tensordot(wts, Fy[:, j], 1) / m for j in range(2)]
        boots[b] = Sb.fit(**HP)
    np.save(OUT / 'bootstrap_coefficients.npy', boots)
    rows = []
    for j, name in enumerate(['occ', 'vir', 'gen']):
        for k in range(44):
            x = boots[:, j, k]
            rows.append(dict(sector=name, term=k + 1, group=GROUP_OF[k], coef=c0[j, k],
                             lo=np.quantile(x, .025), hi=np.quantile(x, .975),
                             sign_stable=float(np.mean(np.sign(x) == np.sign(c0[j, k]))),
                             cv=np.std(x) / max(abs(np.mean(x)), 1e-300)))
    coef = pd.DataFrame(rows); coef.to_csv(OUT / 'bootstrap_coefficients.csv', index=False)
    # ---- 3. attribution stability on 300 test molecules
    ids = man['t9'][:150] + man['t8'][:150]
    feats = [dict(np.load(CACHE / 'feat' / f'qm9_{i}.npz')) for i in ids]
    for f in feats:
        f['n'] = int(f['n'])

    def attributions(c):
        gs, ds = [], []
        for f in feats:
            g, d = first_order(c, f); gs.append(np.abs(g)); ds.append(d)
        gs = np.mean(gs, 0); ds = np.mean(ds, 0)
        gg = np.array([gs[list(qm.GROUPS[g])].sum() for g in GROUPS])
        dg = np.array([ds[list(qm.GROUPS[g])].sum() for g in GROUPS])
        return gs / gs.sum(), ds / ds.sum(), gg / gg.sum(), dg / dg.sum()
    base = attributions(c0)
    sub = boots[:200]
    A = [attributions(c) for c in sub]
    stab = []
    for lvl, idx in [('term_gap', 0), ('term_density', 1), ('group_gap', 2), ('group_density', 3)]:
        X = np.array([a[idx] for a in A])
        rho = [spearmanr(base[idx], x)[0] for x in X]
        top = [np.argmax(x) == np.argmax(base[idx]) for x in X]
        width = np.mean(np.quantile(X, .975, 0) - np.quantile(X, .025, 0))
        stab.append(dict(level=lvl, n_units=X.shape[1], spearman_median=np.median(rho), spearman_p5=np.quantile(rho, .05),
                         top_unit_retained=np.mean(top), mean_ci_width_share=width))
    pd.DataFrame(stab).to_csv(OUT / 'attribution_stability.csv', index=False)
    pd.DataFrame(dict(group=GROUPS, gap_share=base[2], density_share=base[3],
                      gap_lo=np.quantile([a[2] for a in A], .025, 0), gap_hi=np.quantile([a[2] for a in A], .975, 0),
                      dens_lo=np.quantile([a[3] for a in A], .025, 0), dens_hi=np.quantile([a[3] for a in A], .975, 0))).to_csv(OUT / 'group_shares.csv', index=False)
    # ---- 4. reparameterisation and null-direction removal
    T = np.eye(44)
    Gocc = normal_matrices(S, HP['front'], HP['lam'])['gen']
    for g, rg in qm.GROUPS.items():  # within-group Gram-Schmidt in the generator metric
        rg = list(rg)
        if len(rg) < 2:
            continue
        L = np.linalg.cholesky(Gocc[np.ix_(rg, rg)] + 1e-12 * np.eye(len(rg)))
        T[np.ix_(rg, rg)] = np.linalg.inv(L)
    c_rep = fit_transformed(S, T, **HP)
    gen = normal_matrices(S, HP['front'], HP['lam'])['gen']
    ev, V = np.linalg.eigh(gen)
    drop = sorted(set(int(np.argmax(np.abs(V[:, k]))) for k in range(4)))
    keep = np.setdiff1d(np.arange(44), drop)
    c_drop = S.fit(terms=keep, **HP)
    cmp = []
    base_g = attributions(c0)
    for label, c in [('within_group_orthonormal', c_rep), (f'drop_terms_{"_".join(str(d + 1) for d in drop)}', c_drop)]:
        dF, dD, dG = [], [], []
        for f in feats:
            F0, D0 = qm.predict(f['e'], f['M'], f['n'], c0)
            F1, D1 = qm.predict(f['e'], f['M'], f['n'], c)
            m0 = qm.metrics(f, F0, D0); m1 = qm.metrics(f, F1, D1)
            dF.append(m1['matrix'] - m0['matrix']); dD.append(m1['density'] - m0['density'])
            dG.append(abs(m1['gap'] - m1['ref_gap']) - abs(m0['gap'] - m0['ref_gap']))
        at = attributions(c)
        cmp.append(dict(variant=label, d_fock_meV=np.mean(dF), d_density=np.mean(dD), d_gap_mae_eV=np.mean(dG),
                        max_rel_coef_change=float(np.max(np.abs(c - c0)) / np.max(np.abs(c0))),
                        median_rel_coef_change=float(np.median(np.abs(c - c0) / np.maximum(np.abs(c0), 1e-12))),
                        term_gap_spearman=spearmanr(base_g[0], at[0])[0], group_gap_spearman=spearmanr(base_g[2], at[2])[0],
                        term_density_spearman=spearmanr(base_g[1], at[1])[0], group_density_spearman=spearmanr(base_g[3], at[3])[0]))
    pd.DataFrame(cmp).to_csv(OUT / 'reparameterisation.csv', index=False)
    summary = dict(n_dev=len(dev), n_formulas=len(uf), bootstrap=B, hp=HP,
                   sign_stable_all=int((coef.sign_stable == 1).sum()), sign_stable_95=int((coef.sign_stable >= .95).sum()),
                   n_coef=len(coef))
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1)
    print(pd.DataFrame(spec).to_string()); print(pd.DataFrame(null).to_string()); print(pd.DataFrame(stab).to_string())
    print(pd.DataFrame(cmp).T.to_string()); print(summary)


if __name__ == '__main__':
    main()
