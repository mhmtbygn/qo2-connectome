from sector import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#163255",
        "svg.fonttype": "none",
    }
)
navy, blue, teal, gold, rose = "#13335A", "#2462CF", "#00897E", "#EA9221", "#BD455D"


def save(name):
    for ext in ["png", "svg"]:
        plt.savefig("results/" + name + "." + ext, dpi=600)
    plt.close()


def architecture():
    f = plt.figure(figsize=(7, 7))
    a = f.add_axes([0, 0, 1, 1])
    a.axis("off")
    a.set(xlim=(0, 1), ylim=(0, 1))

    def label(x, y, t, size=11, color=navy, w="normal"):
        a.text(x, y, t, ha="center", va="center", fontsize=size, color=color, weight=w)

    def node(x, y, width, title, subtitle, c):
        a.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - 0.052),
                width,
                0.104,
                boxstyle="round,pad=.006,rounding_size=.015",
                lw=1.3,
                edgecolor=c,
                facecolor=c + "0D",
            )
        )
        label(x, y + 0.019, title, 11, c, "bold")
        label(x, y - 0.021, subtitle, 9.5)

    def arrow(x, y, u, v):
        a.annotate(
            "", (u, v), (x, y), arrowprops=dict(arrowstyle="-|>", lw=1.45, color=navy)
        )

    label(0.5, 0.957, "QuantumGenesis-Ω-XAI", 18, navy, "bold")
    node(
        0.5,
        0.852,
        0.92,
        "Molecular geometry",
        "Atomic numbers and Cartesian coordinates in ångströms",
        navy,
    )
    for x in [0.218, 0.694]:
        arrow(x, 0.791, x, 0.735)
    node(0.218, 0.672, 0.355, "Scalar features", "Counts • distances • walks", blue)
    node(
        0.694,
        0.672,
        0.525,
        "Two Fock builds",
        "MINAO density → A → occupied space → B",
        teal,
    )
    arrow(0.218, 0.612, 0.218, 0.546)
    arrow(0.694, 0.612, 0.694, 0.546)
    node(0.218, 0.484, 0.355, "Regression", "Ridge • boosted trees", blue)
    node(
        0.694,
        0.484,
        0.525,
        "Operator correction",
        "26 motifs × 3 orbital sectors → 78 weights",
        teal,
    )
    arrow(0.218, 0.423, 0.218, 0.36)
    arrow(0.694, 0.423, 0.694, 0.36)
    node(0.218, 0.298, 0.355, "Archive targets", "QM7 energy • QM9 gap", blue)
    node(
        0.694,
        0.298,
        0.525,
        "Diagonalization",
        "Gap • density • SCF initialization",
        teal,
    )
    arrow(0.694, 0.239, 0.694, 0.17)
    node(
        0.694,
        0.109,
        0.525,
        "Numerical checks",
        "Symmetry • charge • residual • timing",
        rose,
    )
    node(0.218, 0.109, 0.355, "Training targets", "Converged RHF matrices", gold)
    a.plot([0.395, 0.414, 0.414], [0.109, 0.109, 0.484], color=gold, ls="--")
    a.annotate(
        "",
        (0.434, 0.484),
        (0.411, 0.484),
        arrowprops=dict(arrowstyle="-|>", color=gold),
    )
    save("architecture")


def plot():
    a = pd.read_csv("results/operators.csv")
    d = pd.read_csv("results/extra.csv")
    f, ax = plt.subplots(1, 2, figsize=(7, 3.15), layout="constrained")
    for j, (col, title) in enumerate(
        [("gap", "a   Gap MAE (eV)"), ("density", "b   Mean density error")]
    ):
        v = [
            (abs(d[m + "_gap"] - d.gap) if j == 0 else d[m + "_density"]).mean()
            for m in ["update", "full", "diag", "mix", "sector"]
        ]
        bars = ax[j].barh(
            ["Update", "26 terms", "Diagonal", "Mixing", "78 terms"],
            v,
            color=[navy, blue, gold, rose, teal],
        )
        ax[j].bar_label(bars, fmt="%.3f", padding=3)
        ax[j].set_xlim(0, max(v) * 1.33)
        ax[j].invert_yaxis()
        ax[j].set_title(title, loc="left")
    save("ablation")
    f, ax = plt.subplots(1, 2, figsize=(7, 3.25), layout="constrained")
    for m, c in [("update", navy), ("sector", teal)]:
        e = np.sort(abs(d[m + "_gap"] - d.gap))
        ax[0].plot(e, np.arange(1, 151) / 150, color=c, label=m.capitalize(), lw=2)
    ax[0].legend(frameon=False)
    ax[0].set(xlabel="Absolute gap error (eV)", ylabel="Cumulative fraction")
    ax[0].set_title("a   Eight heavy atoms", loc="left")
    ax[1].boxplot(
        [a["phi" + str(j)] for j in range(3)],
        tick_labels=["Linear", "Quadratic", "Mixed"],
        showfliers=True,
        flierprops={"markersize": 2},
        medianprops={"color": rose, "lw": 2},
    )
    ax[1].axhline(0, color=teal, ls=":")
    ax[1].set_ylabel("Gap contribution (eV)")
    ax[1].set_title("b   First 700 geometries", loc="left")
    save("explanation")
    row = json.load(open("extra.json"))[0]
    z = load(row)
    B = z["B"]
    n = z["n"]
    F = B + np.einsum("i,ijk->jk", np.load("results/sector.npy"), sectors(B, n, z["M"]))
    f, ax = plt.subplots(1, 3, figsize=(7, 2.7), layout="constrained")
    for j, H in enumerate([z["T"], F, F - z["T"]]):
        lim = 0.5 if j < 2 else 0.04
        im = ax[j].imshow(H, vmin=-lim, vmax=lim, cmap="RdBu_r")
        ax[j].set_title(
            ["a   Reference", "b   Estimate", "c   Difference"][j], loc="left"
        )
        f.colorbar(im, ax=ax[j], orientation="horizontal", shrink=0.82)
    save("matrix")


if __name__ == "__main__":
    architecture()
    plot()
