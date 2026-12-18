from data import *
import pandas as pd
from scipy.stats import wilcoxon


def interval(x, g):
    t = pd.DataFrame(dict(x=x, g=g)).groupby("g").x.agg(["sum", "size", "mean"])
    j = np.random.default_rng(28).integers(len(t), size=(5000, len(t)))
    s = t["sum"].values[j].sum(1) / t["size"].values[j].sum(1)
    return [
        len(t),
        x.mean(),
        *np.quantile(s, [0.025, 0.975]),
        wilcoxon(t["mean"]).pvalue,
    ]


def compare(d, names, cohort):
    for key in names:
        e = abs(d[key + "_gap"] - d.gap)
        yield [
            cohort,
            key,
            e.mean(),
            np.sqrt((e**2).mean()),
            e.median(),
            e.max(),
            1 - (e**2).sum() / ((d.gap - d.gap.mean()) ** 2).sum(),
            d[key + "_mae"].mean(),
            d[key + "_density"].mean(),
        ]


if __name__ == "__main__":
    a = pd.read_csv("results/operators.csv")
    b = pd.read_csv("results/extra.csv")
    assert (
        a.groupby("formula").fold.nunique().max() == 1
        and a.id.nunique() == 700
        and b.id.nunique() == 150
        and set(a.id).isdisjoint(b.id)
    )
    stats = []
    metrics = []
    for k, d, m in [
        ("small", a[a.fold < 5], "26"),
        ("seven", a[a.fold == 5], "26"),
        ("eight", b, "sector"),
    ]:
        metrics += list(
            compare(
                d,
                (
                    ["initial", "update", "2", "12", "20", "26"]
                    if m == "26"
                    else ["update", "full", "diag", "mix", "sector"]
                ),
                k,
            )
        )
        for v in ["gap", "density", "mae"]:
            base = abs(d["update_gap"] - d.gap) if v == "gap" else d["update_" + v]
            x = abs(d[m + "_gap"] - d.gap) if v == "gap" else d[m + "_" + v]
            stats.append([k, v, *interval(x - base, d.formula)])
    t = pd.DataFrame(
        stats, columns="group endpoint formulas difference low high p".split()
    )
    idx = np.argsort(t.p.values)
    t.loc[idx, "holm"] = np.minimum(
        1, np.maximum.accumulate(t.p.values[idx] * np.arange(9, 0, -1))
    )
    t.to_csv("results/stats.csv", index=False)
    pd.DataFrame(
        metrics, columns="group model mae rmse median maximum r2 entry density".split()
    ).to_csv("results/metrics.csv", index=False)
