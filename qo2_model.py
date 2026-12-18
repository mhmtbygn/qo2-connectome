"""QuantumOmni-Omega v2 (QO2): learned sector transport of cheap Fock builds.

Builds on omni.py (44-term signed block dictionary, principal-angle transport).
New in v2:
  * streaming sufficient statistics (Gram matrices) so that any training subset,
    term subset or loss weighting is refitted exactly without revisiting data;
  * Fock-consistent generator loss: the virtual-occupied generator is fitted with
    entry weights 1 + lam*(e_a - e_i)^2, because a generator error dK changes the
    Fock operator to first order by the commutator [dK, diag(e)] whose (a,i)
    entry is dK_ai (e_i - e_a);
  * exact Hellmann-Feynman path attribution of the HOMO-LUMO gap to dictionary
    terms and Loewdin-charge attribution of the density change to atoms.
All matrices are in the Loewdin-orthogonal AO basis and Hartree unless noted.
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import numpy as np
from scipy.linalg import expm
import omni
from omni import dictionary, target_rotation, sym, EV, density_xai, diag
from legacy_dictionary import motifs as legacy_motifs

_fourth_paths_loop = omni.fourth_paths


def fourth_paths_fast(V, ids):
    """Vectorized four-step return partition, identical to omni.fourth_paths.
    With P_J the projector on atom J's orbitals and Bd the atom-block-diagonal mask,
    (V P_J V)_II = V_IJ V_JI, so  two = sum_J Bd(V P_J V)^2  (the J = I term vanishes
    because V has zero diagonal blocks) and nested = Bd(V Bd(V^2) V)."""
    D = diag(V @ V, ids)
    two = np.zeros_like(V)
    for J in np.unique(ids):
        m = ids == J
        X = diag(V[:, m] @ V[m, :], ids)
        two += X @ X
    nested = diag(V @ D @ V, ids)
    three = sym(D @ D + nested - 2 * two)
    V2 = V @ V
    return np.stack([sym(two), three, sym(diag(V2 @ V2, ids) - two - three)])


omni.fourth_paths = fourth_paths_fast  # dictionary() resolves this name at call time

P_TERMS = 44
GROUPS = {  # zero-based column ranges of the 44-term dictionary (Table S1 of v1)
    'local/offsite update': range(0, 2),
    'element-conditioned': range(2, 12),
    'two-step paths': range(12, 20),
    'norm-weighted': range(20, 22),
    'three-step paths': range(22, 26),
    'return partitions V': range(26, 29),
    'return partitions J': range(29, 32),
    'return partitions wV': range(32, 35),
    'density-coupled cubes': range(35, 38),
    'density-coupled products': range(38, 41),
    'distance-split update': range(41, 43),
    'V L V': range(43, 44),
}


def load_ref(path):
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    d['z'] = str(d['z'])
    d['n'] = int(d['n'])
    return d


def featurize(d, p=P_TERMS):
    """Dictionary in the B eigenbasis, aligned targets and per-molecule statistics."""
    n = d['n']
    e, u = np.linalg.eigh(sym(d['B']))
    # u^T M_k u for every term; batched matmul (identical to the former einsum, O(k n^3))
    M = u.T @ dictionary(d['A'], d['B'], d['ids'], d['z'], d['r'], n)[:p] @ u
    Te = u.T @ d['T'] @ u
    K = target_rotation(u, d['T'], n)
    R = expm(K)
    S = R.T @ Te @ R - np.diag(e)
    t = np.linalg.eigvalsh(sym(Te))
    st = {}
    for name, X, y in [('occ', M[:, :n, :n], S[:n, :n]), ('vir', M[:, n:, n:], S[n:, n:])]:
        X = X.reshape(len(X), -1)
        st[name + '_G'] = X @ X.T / y.size
        st[name + '_b'] = X @ y.ravel() / y.size
    Xg = M[:, n:, :n]
    de2 = ((e[n:, None] - e[None, :n]) ** 2)
    yg = K[n:, :n]
    Xf = Xg.reshape(len(Xg), -1)
    w = de2.ravel()
    st['gen_G0'] = Xf @ Xf.T / yg.size
    st['gen_b0'] = Xf @ yg.ravel() / yg.size
    st['gen_G1'] = (Xf * w) @ Xf.T / yg.size
    st['gen_b1'] = (Xf * w) @ yg.ravel() / yg.size
    st['front_X'] = np.stack([M[:, n - 1, n - 1], M[:, n, n]])
    st['front_y'] = t[[n - 1, n]] - e[[n - 1, n]]
    feat = dict(e=e, u=u, M=M, Te=Te, K=K, D=u.T @ d['D'] @ u, n=n, ids=d['ids'], z=d['z'])
    return feat, st


def refit_stats(f, c, p=P_TERMS):
    """Rotation-consistent spectral statistics.
    For a fixed predicted rotation R = exp(K(c)), ||R H R^T - T|| = ||H - R^T T R|| (orthogonal
    invariance), so the Fock-optimal sector-block-diagonal H is the block-diagonal part of R^T T R.
    Returns occupied/virtual Gram statistics for that target and the irreducible residual
    sqrt(2)*||(R^T T R)_vo||_F that no block-diagonal H can remove."""
    n, e, M, Te = f['n'], f['e'], f['M'][:p], f['Te']
    K = np.zeros((len(e), len(e)))
    K[n:, :n] = np.einsum('i,ijk->jk', c[2, :p], M[:, n:, :n])
    K[:n, n:] = -K[n:, :n].T
    R = expm(K)
    S = R.T @ Te @ R - np.diag(e)
    st = {}
    for name, X, y in [('occ', M[:, :n, :n], S[:n, :n]), ('vir', M[:, n:, n:], S[n:, n:])]:
        X = X.reshape(len(X), -1)
        st[name + '_G'] = X @ X.T / y.size
        st[name + '_b'] = X @ y.ravel() / y.size
    return st, np.sqrt(2) * np.linalg.norm(S[n:, :n])


def fit(stats, terms=None, ridge=1e-2, front=0.3, lam=0.0):
    """stats: list of per-molecule dicts. Returns c (3 x p) for the chosen columns.
    Columns not in `terms` are zero in the returned 3 x 44 array."""
    p = P_TERMS
    terms = np.arange(p) if terms is None else np.asarray(terms)
    m = len(stats)
    c = np.zeros((3, p))
    for j, name in enumerate(['occ', 'vir', 'gen']):
        if name == 'gen':
            G = sum(s['gen_G0'] + lam * s['gen_G1'] for s in stats) / m
            b = sum(s['gen_b0'] + lam * s['gen_b1'] for s in stats) / m
        else:
            G = sum(s[name + '_G'] for s in stats) / m
            b = sum(s[name + '_b'] for s in stats) / m
            if front:
                X = np.stack([s['front_X'][j] for s in stats])
                y = np.array([s['front_y'][j] for s in stats])
                G = G + front * X.T @ X / m
                b = b + front * X.T @ y / m
        G = G[np.ix_(terms, terms)]
        b = b[terms]
        scale = np.sqrt(np.maximum(np.diag(G), 1e-18))
        Gn = G / scale[:, None] / scale
        c[j, terms] = np.linalg.solve(Gn + ridge * np.eye(len(terms)), b / scale) / scale
    return c


class StatSum:
    """Pre-summed statistics for fast refits over many hyperparameters."""

    def __init__(self, stats):
        m = len(stats)
        self.m = m
        self.S = {k: sum(s[k] for s in stats) / m for k in stats[0] if not k.startswith('front')}
        X = np.stack([s['front_X'] for s in stats])  # m x 2 x p
        y = np.stack([s['front_y'] for s in stats])  # m x 2
        self.FG = [X[:, j].T @ X[:, j] / m for j in range(2)]
        self.Fb = [X[:, j].T @ y[:, j] / m for j in range(2)]

    def fit(self, terms=None, ridge=1e-2, front=0.3, lam=0.0, sectors=(1, 1, 1)):
        p = P_TERMS
        terms = np.arange(p) if terms is None else np.asarray(terms)
        c = np.zeros((3, p))
        for j, name in enumerate(['occ', 'vir', 'gen']):
            if not sectors[j]:
                continue
            if name == 'gen':
                G = self.S['gen_G0'] + lam * self.S['gen_G1']
                b = self.S['gen_b0'] + lam * self.S['gen_b1']
            else:
                G = self.S[name + '_G'] + front * self.FG[j]
                b = self.S[name + '_b'] + front * self.Fb[j]
            G = G[np.ix_(terms, terms)]
            b = b[terms]
            scale = np.sqrt(np.maximum(np.diag(G), 1e-18))
            c[j, terms] = np.linalg.solve(G / scale[:, None] / scale + ridge * np.eye(len(terms)), b / scale) / scale
        return c


def predict(e, M, n, c, parts=False):
    """Sector Hamiltonian H, generator K, transported Fock F = R H R^T, density D = 2 R P R^T."""
    p = c.shape[1]
    M = M[:p]
    H = np.diag(e).astype(float)
    K = np.zeros_like(H)
    H[:n, :n] += np.einsum('i,ijk->jk', c[0], M[:, :n, :n])
    H[n:, n:] += np.einsum('i,ijk->jk', c[1], M[:, n:, n:])
    K[n:, :n] = np.einsum('i,ijk->jk', c[2], M[:, n:, :n])
    K[:n, n:] = -K[n:, :n].T
    a = np.linalg.eigvalsh(H[:n, :n])[-1]
    b = np.linalg.eigvalsh(H[n:, n:])[0]
    shift = max(0., (a - b + 1e-7) / 2)
    H[:n, :n] -= shift * np.eye(n)
    H[n:, n:] += shift * np.eye(len(e) - n)
    R = expm(K)
    F = sym(R @ H @ R.T)
    D = 2 * R[:, :n] @ R[:, :n].T
    return (F, D, K, H, shift) if parts else (F, D)


def legacy78(e, M26, n, old):
    """Predecessor 78-coefficient direct sector correction (results/sector.npy)."""
    H = np.diag(e).astype(float)
    H[:n, :n] += np.einsum('i,ijk->jk', old[0], M26[:, :n, :n])
    H[n:, n:] += np.einsum('i,ijk->jk', old[1], M26[:, n:, n:])
    H[n:, :n] += np.einsum('i,ijk->jk', old[2], M26[:, n:, :n])
    H[:n, n:] = H[n:, :n].T
    w, v = np.linalg.eigh(H)
    return H, 2 * v[:, :n] @ v[:, :n].T


def metrics(f, F, D, ncore=0):
    """Errors against the converged reference. F, D in the B eigenbasis."""
    n = f['n']
    eF = np.linalg.eigvalsh(sym(F))
    t = np.linalg.eigvalsh(sym(f['Te']))
    dF = f['u'] @ (F - f['Te']) @ f['u'].T
    # principal angles between predicted and reference occupied subspaces
    _, vF = np.linalg.eigh(sym(D))
    _, vT = np.linalg.eigh(sym(f['D']))
    s = np.linalg.svd(vF[:, -n:].T @ vT[:, -n:], compute_uv=False)
    ang = np.degrees(np.arccos(np.clip(s.min(), -1, 1)))
    Eb = F - f['Te']  # B-eigenbasis error
    core = slice(0, ncore)
    return dict(gap=(eF[n] - eF[n - 1]) * EV, ref_gap=(t[n] - t[n - 1]) * EV,
                homo_err=(eF[n - 1] - t[n - 1]) * EV, lumo_err=(eF[n] - t[n]) * EV,
                density=np.linalg.norm(D - f['D']), matrix=np.mean(abs(dF)) * EV * 1000,
                max_angle=ang,
                core_row_share=(np.sum(Eb[core] ** 2) + np.sum(Eb[:, core] ** 2) - np.sum(Eb[core, core] ** 2)) / max(np.sum(Eb ** 2), 1e-300))


def fixed_gap(e, M, n, c, order=24):
    """Numerical Hellmann-Feynman path attribution of the gap of H(1) relative to H(0)=diag(e).
    H(t) = diag(e) + t * sum_k Delta_k with Delta_k = c_k M_k on the diagonal sectors.
    d gap/dt = sum_k <L|Delta_k|L> - <H|Delta_k|H> for a nondegenerate frontier pair.
    Returns per-term gap contributions (eV), the shift contribution and the closure residual."""
    p = c.shape[1]
    Mo = M[:p, :n, :n]
    Mv = M[:p, n:, n:]
    x, w = np.polynomial.legendre.leggauss(order)
    contrib = np.zeros((2, p))  # occupied-sector and virtual-sector terms
    for t, a in zip((x + 1) / 2, w / 2):
        Ho = np.diag(e[:n]) + t * np.einsum('i,ijk->jk', c[0], Mo)
        Hv = np.diag(e[n:]) + t * np.einsum('i,ijk->jk', c[1], Mv)
        wo, vo = np.linalg.eigh(Ho)
        wv, vv = np.linalg.eigh(Hv)
        h = vo[:, -1]
        l = vv[:, 0]
        contrib[0] -= a * c[0] * np.einsum('j,ijk,k->i', h, Mo, h)
        contrib[1] += a * c[1] * np.einsum('j,ijk,k->i', l, Mv, l)
    Ho = np.diag(e[:n]) + np.einsum('i,ijk->jk', c[0], Mo)
    Hv = np.diag(e[n:]) + np.einsum('i,ijk->jk', c[1], Mv)
    gap1 = np.linalg.eigvalsh(Hv)[0] - np.linalg.eigvalsh(Ho)[-1]
    gap0 = e[n] - e[n - 1]
    shift = max(0., -gap1 + 1e-7)
    closure = (gap1 - gap0) - contrib.sum()
    return contrib * EV, shift * EV, closure * EV


def gap_attribution(e,M,n,c,order=24,tol=1e-6,adaptive=True):
    """First use the archived rule. Refine by composite quadrature, then
    adaptive integration. Always return the signed residual in eV."""
    base=fixed_gap(e,M,n,c,order)
    if not adaptive or abs(base[2])<tol:return base
    from scipy.integrate import quad_vec
    blocks=[M[:c.shape[1],:n,:n],M[:c.shape[1],n:,n:]]
    updates=[np.tensordot(k,b,1) for k,b in zip(c,blocks)]
    def integrand(t):
        out=[]
        for j,(a,b,d) in enumerate(zip([e[:n],e[n:]],blocks,updates)):
            w,v=np.linalg.eigh(np.diag(a)+t*d)
            V=v[:,abs(w-w[j-1])<=1e-10]
            out.append((2*j-1)*c[j]*np.einsum('ab,kab->k',V@V.T/V.shape[1],b))
        return EV*np.array(out)
    target=base[0].sum()+base[2]
    x,w=np.polynomial.legendre.leggauss(16)
    part=sum(a*integrand((2*i+1+t)/64)/64 for i in range(32) for t,a in zip(x,w))
    if abs(target-part.sum())>=tol:
        part,_=quad_vec(integrand,0,1,epsabs=tol/100,epsrel=1e-10,points=np.arange(1,32)/32)
    return part,base[1],target-part.sum()


def charge_attribution(Phi, u, ids):
    """Loewdin charge change per atom attributed to each term: q_A^k = -sum_{mu in A} (u Phi_k u^T)_{mu mu}."""
    diagAO = np.einsum('ai,kij,aj->ka', u, Phi, u)
    nat = ids.max() + 1
    out = np.zeros((len(Phi), nat))
    for A in range(nat):
        out[:, A] = -diagAO[:, ids == A].sum(1)
    return out


def generator_terms(c, M, n):
    p = c.shape[1]
    T = np.zeros((p, M.shape[1], M.shape[2]))
    T[:, n:, :n] = c[2, :, None, None] * M[:p, n:, :n]
    T[:, :n, n:] = -T[:, n:, :n].transpose(0, 2, 1)
    return T
