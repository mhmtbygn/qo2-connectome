from sector import *

a = json.load(open("small.json"))
b = json.load(open("large.json"))
groups = ["".join(sorted(t[1])) for t in a]
rows = []
for k, (tr, te) in enumerate(
    list(GroupKFold(5).split(a, groups=groups))
    + [(range(len(a)), range(len(a), len(a + b)))]
):
    c = learn([a[j] for j in tr])
    for j in te:
        row = (a + b)[j]
        d = load(row)
        n = d["n"]
        B = d["B"]
        F = B + np.einsum("i,ijk->jk", c, sectors(B, n, d["M"]))
        q, P = state(F, n)
        rows.append(
            dict(
                id=row[0],
                fold=k,
                sector_gap=q,
                sector_mae=abs(F - d["T"]).mean() * ev * 1000,
                sector_density=np.linalg.norm(P - d["D"]),
            )
        )
pd.DataFrame(rows).to_csv("results/follow.csv", index=False)
