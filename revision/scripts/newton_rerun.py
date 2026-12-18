"""Convergence-controlled rerun of the exact-Hessian Newton diagnostics on the 150 Legacy-8
molecules (archived A, B, T, D in QO2_XS/cache; geometries in extra.json).
For QO2 and the two-build input it computes, at the predicted density:
  * the archived protocol: preconditioned MINRES, rtol 1e-6, maxiter 30 (+ info, relative residual)
  * a converged solve: MINRES, rtol 1e-10, maxiter 2000 (+ info, relative residual)
  * LOBPCG lowest eigenvalue: archived settings (tol 1e-4, maxiter 25) and tight settings
    (tol 1e-8, maxiter 500), each with its eigen-residual ||Hv - lam v|| / |lam|, warnings recorded
  * the dense lowest Hessian eigenvalue (explicit Hessian from m matvecs) as the reference value
usage: python newton_rerun.py OUTCSV [NPROC] [LIMIT]"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, warnings, time
import numpy as np, pandas as pd
QO2 = '/home/claude/code/QO2_XS'
sys.path.insert(0, QO2)
import qo2_model as qm, qo2_engine as qe, qo2_physics as ph
from scipy.sparse.linalg import LinearOperator, minres, lobpcg

def one(job):
    i, z, r = job
    try:
        c = np.load(f'{QO2}/cache/{i}.npz')
        mf, X, Y, n, ids = qe.setup(z, r)
        A, B = qe.two_builds(mf, X, n)
        dA = float(max(abs(A - c['A']).max(), abs(B - c['B']).max()))
        d = dict(A=c['A'], B=c['B'], T=c['T'], D=c['D'], n=int(c['n']), ids=ids, z=z, r=np.asarray(r, float))
        f, _ = qm.featurize(d)
        e, u = f['e'], f['u']
        w = np.load(f'{QO2}/qo2_weights.npz')
        Dref = u @ f['D'] @ u.T
        preds = {'two_build': np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)]),
                 'qo2': qm.predict(e, f['M'], n, w['qo2'])[1]}
        build = ph.Builder(mf, X, Y)
        rows = []
        from pyscf.soscf import newton_ah
        for name, Dh in preds.items():
            Dh = u @ Dh @ u.T
            ww, v = np.linalg.eigh(Dh)
            C = X @ v[:, ::-1]
            occ = np.zeros(len(ww)); occ[:n] = 2
            g, h_op, h_diag = newton_ah.gen_g_hop_rhf(mf, C, occ)
            m = len(g)
            def mv(x):
                x = np.asarray(x)
                if x.ndim == 2:
                    return np.stack([h_op(xi) for xi in x.T], 1)
                return h_op(x)
            H = LinearOperator((m, m), matvec=mv, matmat=mv, dtype=float)
            hd = np.abs(h_diag) + 1e-3
            P = LinearOperator((m, m), matvec=lambda x: x / hd if x.ndim == 1 else x / hd[:, None], dtype=float)
            gn = float(np.linalg.norm(g))
            out = dict(id=int(i), model=name, nao=len(e), m=m, g_norm=gn, ab_match=dA)
            for tag, rtol, mi in [('a', 1e-6, 30), ('c', 1e-10, 2000)]:
                it = [0]
                x, info = minres(H, -g, M=P, rtol=rtol, maxiter=mi, callback=lambda xk: it.__setitem__(0, it[0] + 1))
                out[f'step_{tag}'] = float(np.linalg.norm(x)); out[f'info_{tag}'] = int(info)
                out[f'relres_{tag}'] = float(np.linalg.norm(mv(x) + g) / gn); out[f'iters_{tag}'] = it[0]
                out[f'x_{tag}'] = x
            out['step_cos'] = float(out['x_a'] @ out['x_c'] / (np.linalg.norm(out['x_a']) * np.linalg.norm(out['x_c'])))
            out['step_reldiff'] = float(np.linalg.norm(out['x_a'] - out['x_c']) / np.linalg.norm(out['x_c']))
            del out['x_a'], out['x_c']
            # dense Hessian (m <= ~1000 here)
            Hd = mv(np.eye(m)); Hd = (Hd + Hd.T) / 2
            ev = np.linalg.eigvalsh(Hd)
            out['mu_dense'] = float(ev[0]); out['cond_dense'] = float(ev[-1] / ev[0]) if ev[0] > 0 else np.inf
            xe = np.linalg.solve(Hd, -g)
            out['step_exact'] = float(np.linalg.norm(xe))
            X0 = np.zeros((m, 1)); X0[np.argmin(h_diag), 0] = 1
            for tag, tol, mi in [('a', 1e-4, 25), ('c', 1e-8, 500)]:
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter('always')
                    lam, vec = lobpcg(H, X0.copy(), M=P, largest=False, tol=tol, maxiter=mi)
                lam = float(lam[0]); vv = vec[:, 0]
                out[f'mu_{tag}'] = lam
                out[f'eigres_{tag}'] = float(np.linalg.norm(mv(vv) - lam * vv) / (abs(lam) * np.linalg.norm(vv)))
                out[f'lobpcg_warn_{tag}'] = len(wl)
            out['theta_ref'] = float(np.linalg.norm(ph.principal_angles(Dh, Dref, n)))
            rows.append(out)
        return rows, None
    except Exception as exc:
        import traceback
        return [], f'{i}: {exc} {traceback.format_exc()[-400:]}'

if __name__ == '__main__':
    outcsv = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    jobs = [(r[0], r[1], r[2]) for r in json.load(open(f'{QO2}/extra.json'))]
    if lim: jobs = jobs[:lim]
    from multiprocessing import Pool
    rows, errs = [], []; t0 = time.time()
    with Pool(nproc) as p:
        for k, (rr, e) in enumerate(p.imap_unordered(one, jobs)):
            rows += rr
            if e: errs.append(e)
            if k % 10 == 0: print(k, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(outcsv, index=False)
    print('done', len(rows), 'errors', errs[:3], round(time.time() - t0))
