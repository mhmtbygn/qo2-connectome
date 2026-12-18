from data import *
import pandas as pd

a = dict((i, y) for i, z, r, y in read9(sys.argv[1]))
for f in ["operators.csv", "qm9.csv.gz"]:
    d = pd.read_csv("results/" + f)
    assert np.allclose(d.id.map(a), d["archive" if f.startswith("op") else "y"])
    print(f, d.id.nunique(), d.formula.nunique())
