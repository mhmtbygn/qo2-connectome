from sector import *
from sklearn.model_selection import GroupShuffleSplit

a = json.load(open("small.json"))
group = ["".join(sorted(r[1])) for r in a]
tr, ca = next(
    GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(
        a, groups=group
    )
)
c = learn([a[j] for j in tr])


def score(row):
    d = load(row)
    n = d["n"]
    B = d["B"]
    H = B + np.einsum("i,ijk->jk", c, sectors(B, n, d["M"]))
    return dict(
        id=row[0],
        formula="".join(sorted(row[1])),
        pred=state(H, n)[0],
        y=state(d["T"], n)[0],
    )


out = []
for name, rows in [
    ("cal", [a[j] for j in ca]),
    ("seven", json.load(open("large.json"))),
    ("eight", json.load(open("extra.json"))),
]:
    x = pd.DataFrame(list(map(score, rows)))
    x["set"] = name
    x["error"] = abs(x.pred - x.y)
    maxima = np.sort(x.groupby("formula").error.max())
    if name == "cal":
        q = maxima[int(np.ceil(0.95 * (1 + len(maxima)))) - 1]
    x["radius"] = q
    print(
        len(tr),
        name,
        len(x),
        len(maxima),
        q,
        (maxima <= q).mean(),
        (x.error <= q).mean(),
        x.error.mean(),
    )
    out.append(x)
pd.concat(out).to_csv("results/calibration.csv", index=False)
