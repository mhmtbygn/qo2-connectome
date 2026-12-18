from figures import *


def diagnostics():
    row = json.load(open("extra.json"))[0]
    d = load(row)
    B = d["B"]
    n = d["n"]
    F = B + np.einsum("i,ijk->jk", np.load("results/sector.npy"), sectors(B, n, d["M"]))
    f, ax = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    for H, c, k in [
        (B, gold, "Update"),
        (F, teal, "Sector"),
        (d["T"], navy, "Reference"),
    ]:
        ax[0].plot(
            np.arange(-4, 4),
            np.linalg.eigvalsh(H)[n - 4 : n + 4] * ev,
            "o-",
            lw=1,
            ms=4,
            label=k,
            color=c,
        )
    ax[0].set(xlabel="Orbital index relative to LUMO", ylabel="Energy (eV)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("a   Frontier spectrum", loc="left")
    y = pd.read_csv("results/atoms.csv").eV
    ax[1].bar(range(1, 21), y, color=[teal if t > 0 else rose for t in y])
    ax[1].set(
        xlabel="Atom in file order",
        ylabel="Gap contribution (eV)",
        xticks=[1, 5, 10, 15, 20],
    )
    ax[1].set_title("b   Integrated contribution", loc="left")
    save("frontier")
    x = pd.read_csv("results/extra.csv")
    u = pd.read_csv("results/calibration.csv")
    f, ax = plt.subplots(1, 2, figsize=(7, 3.15), layout="constrained")
    for m, l, c in [
        ("minao", "MINAO", navy),
        ("update", "Update", gold),
        ("sector", "Sector", teal),
    ]:
        ax[0].scatter(x[m + "_cycles"].mean(), x[m + "_seconds"].mean(), s=50, color=c)
        ax[0].annotate(
            l,
            (x[m + "_cycles"].mean(), x[m + "_seconds"].mean()),
            xytext=(5, -12 if m == "update" else 5),
            textcoords="offset points",
        )
    ax[0].set(
        xlim=(8.25, 11.15),
        ylim=(0.69, 0.74),
        xlabel="Mean solver cycles",
        ylabel="Mean time (s)",
    )
    ax[0].set_title("a   Eight heavy atoms", loc="left")
    for k, l, c in [("seven", "Seven", blue), ("eight", "Eight", teal)]:
        e = u[u.set == k].groupby("formula").error.max().values
        xx = np.linspace(0, 3, 300)
        ax[1].plot(xx, [(e <= t).mean() for t in xx], color=c, label=l)
    ax[1].axvline(u.radius.iloc[0], ls="--", color=rose)
    ax[1].legend(frameon=False, loc="lower right")
    ax[1].set(xlabel="Half-width (eV)", ylabel="Formula coverage")
    ax[1].set_title("b   Calibration transfer", loc="left")
    save("transfer")


if __name__ == "__main__":
    diagnostics()
