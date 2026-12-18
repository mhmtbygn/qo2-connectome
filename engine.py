import numpy as np, time, json, sys
from pyscf import gto, scf, lib
from pathlib import Path
from multiprocessing import Pool

lib.num_threads(1)
ev = 27.211386245988


def root(S):
    e, u = np.linalg.eigh(S)
    if e.min() < 1e-8:
        raise ValueError("Dependent basis")
    return (u * e**-0.5) @ u.T, (u * e**0.5) @ u.T


def state(A, n):
    e, c = np.linalg.eigh(A)
    return (e[n] - e[n - 1]) * ev, 2 * c[:, :n] @ c[:, :n].T


def setup(z, r, basis="sto-3g", charge=0):
    m = gto.M(
        atom=list(zip(z, r)),
        unit="Angstrom",
        basis=basis,
        charge=charge,
        spin=0,
        verbose=0,
    )
    mf = scf.RHF(m)
    mf.chkfile = None
    mf.conv_tol = 1e-9
    S = mf.get_ovlp()
    X, Y = root(S)
    n = m.nelectron // 2
    assert 0 < n < len(X)
    return mf, X, Y, n


def steps(mf, X, n):
    H = mf.get_hcore()
    d = mf.get_init_guess(key="minao")

    def F(d):
        return X @ (H + mf.get_veff(dm=d)) @ X

    A = F(d)
    B = F(X @ state(A, n)[1] @ X)
    return A, B


def solve(mf, d):
    start = time.perf_counter()
    energy = mf.kernel(dm0=d)
    return energy, mf.cycles, mf.converged, time.perf_counter() - start


def reference(row):
    i, z, r, _ = row
    path = Path(f"cache/{i}.npz")
    if path.exists():
        return
    mf, X, Y, n = setup(z, r)
    A, B = steps(mf, X, n)
    E, k, ok, t = solve(mf, None)
    D = mf.make_rdm1()
    T = X @ mf.get_fock(dm=D) @ X
    ids = np.repeat(
        np.arange(len(z)), np.diff(mf.mol.aoslice_by_atom()[:, 2:], axis=1).ravel()
    )
    np.savez(path, A=A, B=B, T=T, D=Y @ D @ Y, n=n, ids=ids, E=E, k=k, ok=ok, t=t)


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    rows = json.load(open("small.json")) + json.load(open("large.json"))
    with Pool(6) as p:
        list(p.imap_unordered(reference, rows[: int(sys.argv[1])]))
