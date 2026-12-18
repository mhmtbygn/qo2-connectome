"""Evaluation utilities for QO2: model evaluation over saved features, XAI pass."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import numpy as np
import qo2_model as qm

ELEM_CORE = set('CNOF')


def load_feat(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    d['n'] = int(d['n'])
    d['z'] = str(d['z'])
    d['ncore'] = sum(c in ELEM_CORE for c in d['z'])
    return d


def eval_models(args):
    """args = (path, models) where models: dict name -> ('qo2', c) | ('legacy78', old) | ('two_build', None)."""
    path, models = args
    f = load_feat(path)
    n, e, M = f['n'], f['e'], f['M']
    out = []
    for name, (kind, c) in models.items():
        if kind == 'two_build':
            F = np.diag(e)
            D = np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)])
            shift = 0.
        elif kind == 'legacy78':
            F, D = qm.legacy78(e, M[:26], n, c)
            shift = 0.
        else:
            F, D, K, H, shift = qm.predict(e, M, n, c, True)
        m = qm.metrics(f, F, D, ncore=f['ncore'])
        m.update(model=name, shift=shift, trace_err=abs(np.trace(D) - 2 * n), idem=np.linalg.norm(D @ D - 2 * D),
                 comm=np.linalg.norm(F @ D - D @ F), nao=len(e), ncore=f['ncore'])
        out.append(m)
    return path, out


def cert_one(args):
    """Theorem 1 certificate for the predicted operator (orthogonal AO basis), plus an audit
    with the exact inverse that the certificate itself never uses."""
    from omni import resolvent_walk
    path, c = args
    f = load_feat(path)
    n, e, M, u = f['n'], f['e'], f['M'], f['u']
    F, D = qm.predict(e, M, n, c)
    Fa = u @ F @ u.T
    z = complex((e[n - 1] + e[n]) / 2, 2.0)
    G, bound, k, ok = resolvent_walk(Fa, f['ids'], z)
    err = np.linalg.norm(np.linalg.inv(z * np.eye(len(Fa)) - Fa) - G, 2)
    return dict(path=path, bound=bound, error=err, order=k, accepted=bool(ok), violation=bool(err > bound + 1e-12))


def refit_one(args):
    path, c = args
    f = load_feat(path)
    st, res = qm.refit_stats(f, c)
    return path, st, res


def xai_one(args):
    """Term-level density, gap and charge attribution for one molecule and one model."""
    path, c = args
    f = load_feat(path)
    n, e, M, u, ids = f['n'], f['e'], f['M'], f['u'], f['ids']
    F, D, K, H, shift = qm.predict(e, M, n, c, True)
    terms = qm.generator_terms(c, M, n)
    Phi = qm.density_xai(K, terms, n)
    D0 = np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)])
    closure_D = np.linalg.norm(Phi.sum(0) - (D - D0))
    gap_c, gshift, closure_g = qm.gap_attribution(e, M, n, c)
    q = qm.charge_attribution(Phi, u, ids)
    dref = np.array([-np.trace((u @ (f['D'] - D0) @ u.T)[np.ix_(ids == A, ids == A)]) for A in range(ids.max() + 1)])
    z = np.array(list(f['z']))
    return dict(path=path, phi_norm=np.linalg.norm(Phi, axis=(1, 2)), phi_tot=np.linalg.norm(D - D0),
                closure_D=closure_D, gap_occ=gap_c[0], gap_vir=gap_c[1], gap_shift=gshift, closure_g=closure_g,
                q=q, dq_ref=dref, elem=z, charge_sum=q.sum(1))
