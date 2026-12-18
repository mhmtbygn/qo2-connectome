"""QuantumOmni-Omega v2: fresh RHF/STO-3G reference generation.

Each reference stores, in the symmetrically (Loewdin) orthogonalized AO basis:
A, B  first and second Fock builds from the MINAO guess (inference inputs),
T     converged Fock operator, D converged spin-summed density (targets),
n     occupied count, ids zero-based atom index per AO, E total energy,
k     SCF cycles from the default guess, ok convergence flag, t wall time.
Settings identical to the predecessor engine.py (conv_tol 1e-9, MINAO, DIIS).
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import time
import numpy as np
from pathlib import Path

EV = 27.211386245988
BOHR = 0.529177210903


def root(S):
    e, u = np.linalg.eigh(S)
    if e.min() < 1e-8:
        raise ValueError('dependent basis')
    return (u * e**-0.5) @ u.T, (u * e**0.5) @ u.T


def occ_density(A, n):
    e, c = np.linalg.eigh(A)
    return 2 * c[:, :n] @ c[:, :n].T


def setup(z, r, basis='sto-3g'):
    from pyscf import gto, scf, lib
    lib.num_threads(1)
    m = gto.M(atom=list(zip(list(z), np.asarray(r, float))), unit='Angstrom',
              basis=basis, charge=0, spin=0, verbose=0)
    mf = scf.RHF(m)
    mf.chkfile = None
    mf.conv_tol = 1e-9
    X, Y = root(mf.get_ovlp())
    n = m.nelectron // 2
    assert 0 < n < len(X)
    ids = np.repeat(np.arange(len(z)), np.diff(m.aoslice_by_atom()[:, 2:], axis=1).ravel())
    return mf, X, Y, n, ids


def two_builds(mf, X, n):
    H = mf.get_hcore()
    d = mf.get_init_guess(key='minao')
    F = lambda dm: X @ (H + mf.get_veff(dm=dm)) @ X
    A = F(d)
    B = F(X @ occ_density(A, n) @ X)
    return A, B


def reference(job):
    """job = (tag, idx, z, r_angstrom, outdir). Writes outdir/tag_idx.npz."""
    tag, i, z, r, outdir = job
    path = Path(outdir) / f'{tag}_{i}.npz'
    if path.exists():
        return str(path), 'cached'
    try:
        t0 = time.perf_counter()
        mf, X, Y, n, ids = setup(z, r)
        A, B = two_builds(mf, X, n)
        t1 = time.perf_counter()
        E = mf.kernel()
        t2 = time.perf_counter()
        D = mf.make_rdm1()
        T = X @ mf.get_fock(dm=D) @ X
        np.savez(path, A=A, B=B, T=T, D=Y @ D @ Y, n=n, ids=ids, E=E, k=mf.cycles,
                 ok=mf.converged, t=t2 - t1, t_builds=t1 - t0, z=z, r=np.asarray(r, float))
        return str(path), 'ok' if mf.converged else 'unconverged'
    except Exception as exc:  # recorded, never silently dropped
        return str(path), f'error: {exc}'
