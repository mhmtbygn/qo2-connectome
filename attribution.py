from sector import *

row = json.load(open("extra.json"))[0]
d = load(row)
n = d["n"]
B = d["B"]
ids = d["ids"]
C = np.einsum("i,ijk->jk", np.load("results/sector.npy"), sectors(B, n, d["M"]))


# Straight path integral of gap derivative, with degeneracy guard
def integrated(K):
    t, w = np.polynomial.legendre.leggauss(K)
    G = np.zeros_like(B)
    sep = np.inf
    for u, v in zip((t + 1) / 2, w / 2):
        e, Z = np.linalg.eigh(B + u * C)
        sep = min(sep, np.diff(e[n - 2 : n + 2]).min())
        if sep < 1e-7:
            raise ValueError("Near-degenerate frontier")
        G += v * (np.outer(Z[:, n], Z[:, n]) - np.outer(Z[:, n - 1], Z[:, n - 1]))
    return G * C * ev, sep


M, s = integrated(128)
Z, _ = integrated(64)
L = np.eye(ids.max() + 1)[ids]
W = L.T @ M @ L
np.savetxt("results/orbitals.csv", M, delimiter=",")
pd.DataFrame(W.sum(1), columns=["eV"]).to_csv("results/atoms.csv")
np.savetxt("results/pairs.csv", W, delimiter=",")
print(
    row[0],
    row[1],
    s,
    np.max(abs(M - Z)),
    abs(M.sum() - state(B + C, n)[0] + state(B, n)[0]),
    M.sum(),
    W.sum(1),
)
