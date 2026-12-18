"""Independent validation from stored predictions and reference matrices."""

import pandas as pd, numpy as np
from scipy.linalg import eigvalsh
from pathlib import Path
from scipy.io import loadmat
import sys

R = Path("results")
a = pd.read_csv(R / "operators.csv")
b = pd.read_csv(R / "extra.csv")
assert a.merge(pd.read_csv(R / "follow.csv"), on=["id", "fold"]).shape[0] == 700
for df in [a, b]:
    for row in df.itertuples():
        with np.load("cache/%s.npz" % row.id) as f:
            e = eigvalsh(f["T"])
            n = int(f["n"])
            assert abs((e[n] - e[n - 1]) * 27.211386245988 - row.gap) < 1e-9
            assert f["ok"] and abs(np.trace(f["D"]) - 2 * n) < 1e-7
for ds in ["qm7", "qm9"]:
    d = pd.read_csv(R / (ds + ".csv.gz"))
    assert not d.duplicated(["id", "model"]).any()
    if ds == "qm7" and len(sys.argv) > 1:
        f = loadmat(Path(sys.argv[1]) / "qm7.mat")
        assert np.allclose(d.y, f["T"].ravel()[d.id])
        assert all(set(g.id) == set(f["P"][k]) for k, g in d.groupby("fold"))
    for m, g in d.groupby("model"):
        e = np.abs(g.pred - g.y)
        print(
            ds,
            m,
            len(e),
            e.mean(),
            np.sqrt(np.mean(e**2)),
            e.median(),
            e.max(),
            1 - (e**2).sum() / ((g.y - g.y.mean()) ** 2).sum(),
        )
assert (a.weyl < 1e-8).all() and a.closure.max() < 1e-8
print("Reference eigenvalues, charge, uniqueness and bounds passed.")
