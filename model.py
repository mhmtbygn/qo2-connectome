from engine import *
import pandas as pd
from sklearn.model_selection import GroupKFold
from itertools import product


def motifs(A, B, ids, z):
    U = B - A
    local = ids[:, None] == ids
    V = B * (~local)
    el = np.array(list(z))[ids]
    w = np.array([np.linalg.norm(V[ids == i]) for i in range(len(z))])[ids]
    W = w[:, None] + w

    def sym(M):
        return (M + M.T) / 2

    M = [U * local, U * (~local)]
    for e in "HCNOF":
        h = (el == e).astype(float)
        M.extend([U * local * h, U * (~local) * (h[:, None] + h)])
    # Split two-step paths by endpoints. Use the off-site part of the update.
    J = U * (~local)
    for R in (sym(V @ J), J @ J, sym(V @ (U * local)), U @ U):
        M.extend([R * local, R * (~local)])
    # Layer graph coupling and cubic paths
    M.extend(
        [
            U * W * local,
            U * W * (~local),
            V @ J @ V,
            sym(V @ V @ J),
            J @ J @ J,
            sym(V @ V @ (U * local)),
        ]
    )
    return np.stack(M)


def load(row):
    i, z, r, y = row
    with np.load(f"cache/{i}.npz") as f:
        d = dict(f)
    assert d["ok"]
    M = motifs(d["A"], d["B"], d["ids"], z)
    L = M.reshape(len(M), -1)
    return dict(**d, M=M, G=L @ L.T, b=L @ (d["T"] - d["B"]).ravel(), row=row)


def fit(data, p=26):
    G = sum(x["G"][:p, :p] for x in data)
    b = sum(x["b"][:p] for x in data)
    return np.linalg.solve(G + 1e-5 * np.eye(p), b)


def evaluate(d, c, fold):
    A, B, T, n, M = [d[k] for k in ("A", "B", "T", "n", "M")]
    i, z, r, y = d["row"]
    g, P = state(T, n)
    out = dict(
        id=i, formula="".join(sorted(z)), fold=fold, gap=g, archive=y, nao=len(A)
    )
    H = {"initial": A, "update": B}
    for p in (2, 12, 20, 26):
        H[str(p)] = B + np.einsum("i,ijk->jk", c[p], M[:p])
    for name, F in H.items():
        q, D = state(F, n)
        delta = F - T
        out.update(
            {
                name + "_gap": q,
                name + "_density": np.linalg.norm(D - d["D"]),
                name + "_mae": abs(delta).mean() * ev * 1000,
                name + "_norm": np.linalg.norm(delta, 2) * ev,
            }
        )
    F = H["26"]
    q, D = state(F, n)
    out.update(
        herm=abs(F - F.T).max(),
        trace=abs(D.trace() - 2 * n),
        idem=np.linalg.norm(D @ D - 2 * D),
        occ=np.linalg.eigvalsh(D).min(),
        weyl=abs(q - g) - 2 * out["26_norm"],
    )
    # Exact Shapley values for three additive operator families
    L = np.stack(
        [
            np.einsum("i,ijk->jk", c[26][l:h], M[l:h])
            for l, h in [(0, 12), (12, 20), (20, 26)]
        ]
    )
    game = {
        s: state(B + np.einsum("i,ijk->jk", s, L), n)[0]
        for s in product([0, 1], repeat=3)
    }
    for j in range(3):
        out["phi" + str(j)] = sum(
            (game[tuple(1 if k == j else b for k, b in enumerate(s))] - v)
            / [3, 6, 3][sum(s)]
            for s, v in game.items()
            if not s[j]
        )
    out["closure"] = abs(q - game[0, 0, 0] - sum(out["phi" + str(j)] for j in range(3)))
    return out


if __name__ == "__main__":
    a = json.load(open("small.json"))
    b = json.load(open("large.json"))
    x = [load(t) for t in a + b]
    groups = ["".join(sorted(t[1])) for t in a]
    folds = list(GroupKFold(5).split(a, groups=groups)) + [
        (range(len(a)), range(len(a), len(x)))
    ]
    rows = []
    for k, (tr, te) in enumerate(folds):
        c = {p: fit([x[i] for i in tr], p) for p in [2, 12, 20, 26]}
        np.save(f"results/model{k}.npy", c[26])
        for j in te:
            rows.append(evaluate(x[j], c, k))
    pd.DataFrame(rows).to_csv("results/operators.csv", index=False)
