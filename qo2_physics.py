"""Physical self-consistency diagnostics and an instrumented DIIS solver.

Everything here works in the Loewdin-orthogonal AO basis (S = I), with spin-summed
densities (tr D = 2n). `Builder` wraps a PySCF mean-field object and counts every
Fock build, i.e. every call of get_veff.

Diagnostics for a predicted pair (F_hat, D_hat), with G = F_HF[D_hat]:
  comm   ||G D_hat - D_hat G||_F          physical commutator (SCF) residual
  disc   ||F_hat - G||_F                  predicted-to-physical Fock discrepancy
  stat   ||Q G P||_F, P = D_hat/2         occupied-virtual stationarity residual
  dE     E[D_hat] - E_ref                 energy residual (variational, >= 0 for an
                                          idempotent D_hat only if E_ref is the RHF minimum)
  dk     ||Q G P||_F / delta,  delta = lambda_{n+1}(G) - max Ritz_occ(G)
         Davis-Kahan sin(theta) bound on the distance between span(D_hat) and the
         aufbau subspace of G (proved when delta > 0; checked numerically here)
  phi    ||D_hat - Phi(D_hat)||_F, Phi(D) = aufbau density of F_HF[D]
  q1     ||Phi(Phi(D_hat)) - Phi(D_hat)|| / ||Phi(D_hat) - D_hat||   one-step contraction estimate
  newton ||x_N||, x_N = -H^{-1} g   Newton step in orbital-rotation coordinates (exact
         RHF orbital Hessian, solved iteratively), and mu = lowest Hessian eigenvalue
"""
import time
import numpy as np
from scipy.linalg import eigh

EV = 27.211386245988


def aufbau(F, n):
    w, v = np.linalg.eigh((F + F.T) / 2)
    return 2 * v[:, :n] @ v[:, :n].T, w, v


class Builder:
    def __init__(self, mf, X, Y):
        self.mf, self.X, self.Y = mf, X, Y
        self.h = mf.get_hcore()
        self.enuc = mf.energy_nuc()
        self.calls = 0
        self.t = 0.0

    def __call__(self, Do):
        """Fock operator (orthogonal basis) and total energy of density Do."""
        t0 = time.perf_counter()
        Dao = self.X @ Do @ self.X
        V = self.mf.get_veff(dm=Dao)
        self.calls += 1
        self.t += time.perf_counter() - t0
        F = self.X @ (self.h + V) @ self.X
        E = float(np.einsum('ij,ji->', Dao, self.h + 0.5 * V) + self.enuc)
        return F, E

    def energy_from(self, Do, Fo):
        """Energy of Do when its Fock operator Fo is already known (no build)."""
        Dao = self.X @ Do @ self.X
        Fao = self.Y @ Fo @ self.Y
        return float(0.5 * np.einsum('ij,ji->', Dao, self.h + Fao) + self.enuc)


def principal_angles(D1, D2, n):
    _, v1 = np.linalg.eigh(D1)
    _, v2 = np.linalg.eigh(D2)
    s = np.linalg.svd(v1[:, -n:].T @ v2[:, -n:], compute_uv=False)
    return np.arccos(np.clip(s, -1, 1))


def diagnostics(build, Fh, Dh, n, Eref, Dref, newton=False, mf=None):
    out = {}
    G, E = build(Dh)
    P = Dh / 2
    Q = np.eye(len(P)) - P
    out['dE_mEh'] = (E - Eref) * 1e3
    out['comm'] = np.linalg.norm(G @ Dh - Dh @ G)
    out['disc'] = np.linalg.norm(Fh - G)
    out['stat'] = np.linalg.norm(Q @ G @ P)
    # Ritz values of G on the predicted occupied space and exact spectrum of G
    w, v = np.linalg.eigh(Dh)
    Vo = v[:, -n:]
    ritz = np.linalg.eigvalsh(Vo.T @ G @ Vo)
    DG, lam, _ = aufbau(G, n)
    delta = lam[n] - ritz.max()
    out['delta_Eh'] = delta
    sin_true = np.linalg.norm(np.sin(principal_angles(Dh, DG, n)))
    out['sin_to_aufbau'] = sin_true
    out['dk_bound'] = out['stat'] / delta if delta > 0 else np.inf
    out['dk_holds'] = bool(delta > 0 and sin_true <= out['dk_bound'] * (1 + 1e-9) + 1e-12)
    out['sin_to_ref'] = np.linalg.norm(np.sin(principal_angles(Dh, Dref, n)))
    out['dens_err'] = np.linalg.norm(Dh - Dref)
    out['phi'] = np.linalg.norm(Dh - DG)
    G2, _ = build(DG)
    DG2, _, _ = aufbau(G2, n)
    out['q1'] = np.linalg.norm(DG2 - DG) / max(out['phi'], 1e-300)
    out['q_required'] = 1 - out['phi'] / max(out['dens_err'], 1e-300)
    out['contraction_bound'] = out['phi'] / (1 - out['q1']) if out['q1'] < 1 else np.inf
    out['contraction_holds'] = bool(out['dens_err'] <= out['contraction_bound'])
    if newton:
        out.update(newton_diag(mf, build, Dh, n, Dref))
    return out, G, E


def newton_diag(mf, build, Dh, n, Dref):
    """Exact-Hessian Newton step at D_hat (PySCF second-order machinery)."""
    from pyscf.soscf import newton_ah
    from scipy.sparse.linalg import LinearOperator, minres, lobpcg
    w, v = np.linalg.eigh(Dh)
    C = build.X @ v[:, ::-1]  # occupied (largest occupation) first
    occ = np.zeros(len(w)); occ[:n] = 2
    g, h_op, h_diag = newton_ah.gen_g_hop_rhf(mf, C, occ)
    build.calls += 1  # gen_g_hop builds the Fock operator of D_hat once
    m = len(g)
    calls = [0]

    def mv(x):
        x = np.asarray(x)
        if x.ndim == 2:
            calls[0] += x.shape[1]
            return np.stack([h_op(xi) for xi in x.T], 1)
        calls[0] += 1
        return h_op(x)
    H = LinearOperator((m, m), matvec=mv, matmat=mv, dtype=float)
    hd = np.abs(h_diag) + 1e-3
    P = LinearOperator((m, m), matvec=lambda x: x / hd if x.ndim == 1 else x / hd[:, None], dtype=float)
    x, info = minres(H, -g, M=P, rtol=1e-6, maxiter=30)
    try:  # lowest Hessian eigenvalue, preconditioned LOBPCG (Davidson-like)
        X0 = np.zeros((m, 1)); X0[np.argmin(h_diag), 0] = 1
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            lam, _ = lobpcg(H, X0, M=P, largest=False, tol=1e-4, maxiter=25)
        mu = float(lam[0])
    except Exception:
        mu = np.nan
    build.calls += calls[0]
    gn = float(np.linalg.norm(g))
    theta_ref = float(np.linalg.norm(principal_angles(Dh, Dref, n)))
    return dict(g_norm=gn, newton_step=float(np.linalg.norm(x)), newton_info=int(info),
                mu=mu, kantorovich=2 * gn / mu if mu > 0 else np.inf,
                theta_ref=theta_ref, hess_matvecs=calls[0])


class DIIS:
    def __init__(self, space=8):
        self.F, self.E, self.space = [], [], space

    def push(self, F, err):
        self.F.append(F); self.E.append(err)
        if len(self.F) > self.space:
            self.F.pop(0); self.E.pop(0)

    def pop(self):
        self.F.pop(); self.E.pop()

    def extrapolate(self):
        k = len(self.F)
        if k == 1:
            return self.F[0]
        B = np.empty((k + 1, k + 1))
        B[-1, :] = B[:, -1] = -1; B[-1, -1] = 0
        for i in range(k):
            for j in range(i + 1):
                B[i, j] = B[j, i] = np.vdot(self.E[i], self.E[j])
        rhs = np.zeros(k + 1); rhs[-1] = -1
        try:
            c = np.linalg.solve(B, rhs)[:k]
        except np.linalg.LinAlgError:
            c = np.linalg.lstsq(B, rhs, rcond=None)[0][:k]
        return sum(ci * Fi for ci, Fi in zip(c, self.F))


def scf(build, n, D, F=None, E=None, diis=None, etol=1e-9, gtol=np.sqrt(1e-9), maxit=100):
    """Roothaan iterations with CDIIS (PySCF convention: DIIS from the first cycle,
    convergence when |dE| < etol and ||2 C_v^T F C_o|| < gtol). Returns final energy,
    density, iterations and whether it converged; builds are counted by `build`."""
    diis = diis or DIIS()
    if F is None:
        F, E = build(D)
    for it in range(1, maxit + 1):
        diis.push(F, F @ D - D @ F)
        Fx = diis.extrapolate()
        Dn, _, v = aufbau(Fx, n)
        Fn, En = build(Dn)
        g = 2 * np.linalg.norm(v[:, n:].T @ Fn @ v[:, :n])
        if abs(En - E) < etol and g < gtol:
            return dict(E=En, D=Dn, it=it, conv=True)
        D, F, E = Dn, Fn, En
    return dict(E=E, D=D, it=maxit, conv=False)


def solver_variants(build, n, D0, A, B, Dh, Fh, t_model, Eref):
    """Compare MINAO-started DIIS with model-assisted variants. Every Fock build is
    counted, including A and B. Wall time excludes the shared integral setup."""
    res = {}
    D1, _, _ = aufbau(A, n)

    def run(name, fn):
        c0, t0 = build.calls, time.perf_counter()
        r = fn()
        res[name] = dict(builds=build.calls - c0 + r.pop('extra_builds', 0),
                         wall=time.perf_counter() - t0 + r.pop('extra_time', 0.0),
                         conv=r['conv'], E_err=r['E'] - Eref, accepted=r.get('accepted', np.nan))

    run('minao', lambda: scf(build, n, D0))

    def guess():
        # A and B are two extra builds before the model guess is available
        tb = time.perf_counter(); build(D0); build(D1)
        r = scf(build, n, Dh)
        r['extra_time'] = t_model
        return r
    run('qo2_guess', guess)

    def history(Dstart, gate):
        tb = time.perf_counter()
        Fa, Ea = build(D0)
        Fb, Eb = build(D1)
        d = DIIS(); d.push(Fa, Fa @ D0 - D0 @ Fa); d.push(Fb, Fb @ D1 - D1 @ Fb)
        G, Eg = build(Dstart)
        accepted = True
        if gate:
            rb = np.linalg.norm(Fb @ D1 - D1 @ Fb)
            rg = np.linalg.norm(G @ Dstart - Dstart @ G)
            accepted = (Eg < Eb) and (rg < rb)
        if accepted:
            r = scf(build, n, Dstart, G, Eg, diis=d)
        else:  # fall back to the unmodified DIIS trajectory from A and B
            r = scf(build, n, D1, Fb, Eb, diis=_pop_last(d))
        r['extra_time'] = t_model
        r['accepted'] = float(accepted)
        return r
    run('insert', lambda: history(Dh, False))
    run('insert_gated', lambda: history(Dh, True))
    Dblend = 0.5 * Dh + 0.5 * aufbau(DIIS_two(A, D0, B, D1), n)[0]
    run('insert_blend', lambda: history(Dblend, False))
    return res


def _pop_last(d):
    d.pop()  # remove B; scf() pushes it again with the same error vector
    return d


def DIIS_two(A, D0, B, D1):
    d = DIIS(); d.push(A, A @ D0 - D0 @ A); d.push(B, B @ D1 - D1 @ B)
    return d.extrapolate()
