from data import *
import scipy.io as io, pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score
from sklearn.kernel_ridge import KernelRidge


def features(z, r):
    a = np.array([dict(H=0, C=1, N=2, O=3, F=4, S=4)[s] for s in z])
    D = cdist(r, r)
    i, j = np.triu_indices(len(a), 1)
    p = np.minimum(a[i], a[j]) * 5 + np.maximum(a[i], a[j])
    d = D[i, j]
    u = np.array([0.31, 0.76, 0.71, 0.66, 0.57 if "S" not in z else 1.05])[a]
    W = 1 / (1 + np.exp(np.clip(14 * (D / (u[:, None] + u) - 1.17), -50, 50))) - np.eye(
        len(a)
    )
    G = np.eye(5)[a]
    L = W @ G
    b = np.array(
        [
            np.bincount(p, weights=np.exp(-(((d - c) / w) ** 2)), minlength=25).reshape(
                5, 5
            )[np.triu_indices(5)]
            for c, w in [
                (1, 0.12),
                (1.23, 0.1),
                (1.4, 0.11),
                (1.55, 0.14),
                (2.4, 0.4),
                (3.4, 0.7),
            ]
        ]
    )
    R = W @ W
    return np.r_[
        G.sum(0),
        b.ravel(),
        np.einsum("ia,ib,ic->abc", G, L, L)[:, *np.triu_indices(5)].ravel(),
        np.array([np.diag(M) @ G for M in (R, R @ W, R @ R)]).ravel(),
    ]


def run(ds, I, Z, X, y, fold, C=None):
    records = []
    for k, (tr, te) in enumerate(fold):
        for name, n in [
            ("counts", 5),
            ("pairs", 95),
            ("paths", 185),
            ("boost", 185),
        ] + ([("CM", 0)] if C is not None else []):
            a = C if name == "CM" else X[:, :n]
            model = (
                KernelRidge(alpha=1e-5, kernel="laplacian", gamma=0.001)
                if name == "CM"
                else (
                    HistGradientBoostingRegressor(
                        max_iter=180, random_state=17, early_stopping=False
                    )
                    if name == "boost"
                    else Ridge(alpha=0.01)
                )
            )
            base = Ridge(alpha=1e-6).fit(X[tr, :5], y[tr])
            offset = (
                base.predict(X[:, :5]) if name in ["CM", "boost"] else np.zeros(len(y))
            )
            pred = model.fit(a[tr], (y - offset)[tr]).predict(a[te]) + offset[te]
            records.append(
                pd.DataFrame(
                    dict(
                        id=I[te], formula=Z[te], fold=k, model=name, y=y[te], pred=pred
                    )
                )
            )
    df = pd.concat(records)
    df.to_csv("results/" + ds + ".csv.gz", index=False)
    print(ds, len(X), X.shape, flush=True)
    for m, v in df.groupby("model"):
        e = abs(v.y - v.pred)
        print(
            m,
            e.mean(),
            np.sqrt((e**2).mean()),
            e.median(),
            e.max(),
            r2_score(v.y, v.pred),
            flush=True,
        )


if __name__ == "__main__":
    root = sys.argv[1]
    f = io.loadmat(Path(root) / "qm7.mat")
    I = np.arange(7165)
    assert np.array_equal(np.sort(f["P"].ravel()), I)
    z = [
        "".join({1: "H", 6: "C", 7: "N", 8: "O", 16: "S"}[i] for i in a if i)
        for a in f["Z"]
    ]
    X = np.stack([features(s, r[: len(s)] * 0.529177210903) for s, r in zip(z, f["R"])])
    C = np.array(
        [
            c[np.ix_(j, j)].ravel()
            for c in f["X"]
            for j in [np.argsort(-np.linalg.norm(c, axis=1))]
        ]
    )
    run(
        "qm7",
        I,
        np.array(["".join(sorted(s)) for s in z]),
        X,
        f["T"].ravel().astype(float),
        [(np.setdiff1d(I, t), t) for t in f["P"]],
        C,
    )
    I, Z, X, y = zip(
        *[(i, "".join(sorted(s)), features(s, r), v) for i, s, r, v in read9(root)]
    )
    X = np.stack(X)
    Z = np.array(Z)
    I = np.array(I)
    y = np.array(y)
    folds = list(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=17).split(X, y, Z)
    )
    np.savez("lite.npz", I=I, Z=Z, X=X, y=y)
    run("qm9", I, Z, X, y, folds)
