from sector import *
from scipy.spatial.transform import Rotation
from scipy.linalg import block_diag


def check(row):
    d = load(row)
    i, z, r, y = row
    B = d["B"]
    M = d["M"]
    n = d["n"]
    ids = d["ids"]
    c = np.load("results/model5.npy")
    H = B + np.einsum("i,ijk->jk", c, M)
    # Physical rigid transform and reversed atom order, STO-3G s,p
    R = Rotation.from_rotvec([0.3, 0.5, -0.4]).as_matrix()
    U = block_diag(*[np.eye(1) if e == "H" else block_diag(np.eye(2), R) for e in z])
    perm = np.concatenate([np.where(ids == k)[0] for k in reversed(range(len(z)))])

    def recalc(zz, rr, ii):
        mf, X, Y, n = setup(zz, rr)
        a, b = steps(mf, X, n)
        return b + np.einsum("i,ijk->jk", c, motifs(a, b, ii, zz))

    rot = recalc(z, np.array(r) @ R.T + 2, ids)
    rev = recalc(z[::-1], r[::-1], len(z) - 1 - ids[perm])
    # Cubic walk partition: constant, two distinct, three distinct vertices
    D = H * (ids[:, None] == ids)
    V = H - D
    parts = np.array(
        [np.trace(D @ D @ D), 3 * np.trace(D @ V @ V), np.trace(V @ V @ V)]
    )
    exact = (np.linalg.eigvalsh(H) ** 3).sum()
    bound = len(H) * np.linalg.norm(V, 2) ** 3
    return dict(
        id=i,
        rotation=abs(rot - U @ H @ U.T).max(),
        permutation=abs(rev - H[np.ix_(perm, perm)]).max(),
        moment=abs(parts.sum() - exact),
        triangle=parts[2],
        bound=bound,
    )


def stress():
    for name, geom, charge, spin in [
        ("H2_" + str(r), f"H 0 0 0; H 0 0 {r}", 0, 0) for r in [0.55, 0.74, 1.3, 2.5]
    ] + [
        ("HeH+", "He 0 0 0;H 0 0 .78", 1, 0),
        ("CO", "C 0 0 0;O 0 0 1.13", 0, 0),
        ("CO2", "O 0 0 -1.16;C 0 0 0;O 0 0 1.16", 0, 0),
        ("N2", "N 0 0 0; N 0 0 1.1", 0, 0),
        ("O2", "O 0 0 0; O 0 0 1.21", 0, 2),
        ("water", "O 0 0 0; H .757 0 .586;H -.757 0 .586", 0, 0),
    ]:
        m = gto.M(atom=geom, spin=spin, charge=charge, basis="sto-3g", verbose=0)
        mf = scf.UHF(m) if spin else scf.RHF(m)
        E, k, ok, t = solve(mf, None)
        D = mf.make_rdm1()
        yield dict(
            name=name,
            E=E,
            nerr=abs(np.trace((D.sum(0) if spin else D) @ mf.get_ovlp()) - m.nelectron),
            cycles=k,
            success=ok,
        )


if __name__ == "__main__":
    rows = json.load(open("large.json"))
    with Pool(3) as p:
        df = pd.DataFrame(p.map(check, rows))
    df.to_csv("results/symmetry.csv", index=False)
    pd.DataFrame(stress()).to_csv("results/stress.csv", index=False)
    assert (
        df.rotation.max() < 1e-8
        and df.permutation.max() < 1e-8
        and (df.triangle.abs() <= df.bound + 1e-9).all()
    )
