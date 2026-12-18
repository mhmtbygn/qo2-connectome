from sector import *
from scipy.io import savemat

r = json.load(open("small.json"))[0]
d = load(r)
savemat(
    "fixture.mat",
    dict(
        A=d["A"],
        B=d["B"],
        ids=d["ids"] + 1,
        z=r[1],
        n=int(d["n"]),
        expected=np.moveaxis(sectors(d["B"], d["n"], d["M"]), 0, -1),
    ),
)
