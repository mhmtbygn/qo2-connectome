from model import *


def benchmark(task):
    row, k = task
    i, z, r, _ = row
    c = np.load(f"results/model{k}.npy")
    with np.load(f"cache/{i}.npz") as f:
        ref = dict(f)
    out = dict(id=i, fold=k)
    for method in np.random.default_rng(i).permutation(
        ["minao", "atom", "1e", "update", "learned"]
    ):
        start = time.perf_counter()
        mf, X, Y, n = setup(z, r)
        if method in ["update", "learned"]:
            A, B = steps(mf, X, n)
            if method == "learned":
                B += np.einsum("i,ijk->jk", c, motifs(A, B, ref["ids"], z))
            P = state(B, n)[1]
            d = X @ P @ X
        else:
            d = mf.get_init_guess(key=method)
        E, cycles, ok, t = solve(mf, d)
        elapsed = time.perf_counter() - start
        R = X @ mf.get_fock(dm=d) @ X
        P = Y @ d @ Y
        out.update(
            {
                method + "_" + key: v
                for key, v in dict(
                    seconds=elapsed,
                    cycles=cycles,
                    success=int(ok),
                    energy=abs(E - ref["E"]),
                    density=np.linalg.norm(Y @ mf.make_rdm1() @ Y - ref["D"]),
                    residual=np.linalg.norm(R @ P - P @ R),
                ).items()
            }
        )
    return out


if __name__ == "__main__":
    df = pd.read_csv("results/operators.csv").set_index("id")
    rows = json.load(open("small.json")) + json.load(open("large.json"))
    with Pool(5) as pool:
        pd.DataFrame(
            pool.map(benchmark, [(t, int(df.loc[t[0], "fold"])) for t in rows])
        ).to_csv("results/scf.csv", index=False)
