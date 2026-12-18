from model import *


def sectors(B, n, M):
    P = state(B, n)[1] / 2
    Q = np.eye(len(P)) - P
    H = P @ M @ P
    L = Q @ M @ Q
    return np.concatenate([H, L, M - H - L])


def learn(rows):
    G = np.zeros((78, 78))
    b = np.zeros(78)
    for row in rows:
        d = load(row)
        R = sectors(d["B"], d["n"], d["M"]).reshape(78, -1)
        G += R @ R.T
        b += R @ (d["T"] - d["B"]).ravel()
    return np.linalg.solve(G + 1e-5 * np.eye(78), b)


def test(task):
    row, c, c26 = task
    i, z, r, y = row
    d = load(row)
    n = d["n"]
    T = d["T"]
    B = d["B"]
    g = state(T, n)[0]
    out = dict(id=i, formula="".join(sorted(z)), gap=g)
    L = np.einsum(
        "ij,ijkl->ikl",
        c.reshape(3, -1),
        sectors(B, n, d["M"]).reshape(3, 26, len(B), len(B)),
    )
    F = B + L.sum(0)
    A = B + np.einsum("i,ijk->jk", c26, d["M"])
    for key, H in [
        ("update", B),
        ("full", A),
        ("diag", B + L[0] + L[1]),
        ("mix", B + L[2]),
        ("sector", F),
    ]:
        q, P = state(H, n)
        out.update(
            {
                key + "_gap": q,
                key + "_density": np.linalg.norm(P - d["D"]),
                key + "_mae": abs(T - H).mean() * ev * 1000,
            }
        )
    for key in np.random.default_rng(i).permutation(["minao", "update", "sector"]):
        t = time.perf_counter()
        mf, X, Y, n = setup(z, r)
        dm = None
        if key != "minao":
            a, b = steps(mf, X, n)
            if key == "sector":
                ids = np.repeat(
                    np.arange(len(z)),
                    np.diff(mf.mol.aoslice_by_atom()[:, 2:], axis=1).ravel(),
                )
                b += np.einsum("i,ijk->jk", c, sectors(b, n, motifs(a, b, ids, z)))
            dm = X @ state(b, n)[1] @ X
        E, k, ok, _ = solve(mf, dm)
        out.update(
            {
                key + "_seconds": time.perf_counter() - t,
                key + "_cycles": k,
                key + "_energy": abs(E - d["E"]),
                key + "_ok": int(ok),
            }
        )
    return out


if __name__ == "__main__":
    a = json.load(open("small.json"))
    b = json.load(open("extra.json"))
    c = learn(a)
    np.save("results/sector.npy", c)
    with Pool(5) as pool:
        pd.DataFrame(
            pool.map(test, [(r, c, np.load("results/model5.npy")) for r in b])
        ).to_csv("results/extra.csv", index=False)
