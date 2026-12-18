import numpy as np, tarfile, sys, json
from collections import Counter
from pathlib import Path


def read9(root):
    bad = {
        int(t.split()[0])
        for t in open("exclusion")
        if t.split() and t.split()[0].isdigit()
    }
    assert len(bad) == 3054
    seen = set()
    with tarfile.open(Path(root) / "dsgdb9nsd.xyz.tar.bz2", "r|bz2") as f:
        for m in f:
            if not m.name.endswith(".xyz"):
                continue
            l = f.extractfile(m).read().decode().replace("*^", "e").splitlines()
            n = int(l[0])
            p = l[1].split()
            i = int(p[1])
            assert i not in seen and int(m.name[-10:-4]) == i
            seen.add(i)
            if i in bad:
                continue
            a = [t.split() for t in l[2 : 2 + n]]
            z = "".join(t[0] for t in a)
            r = np.array([t[1:4] for t in a], float)
            assert len(z) == n and set(z) <= set("HCNOF") and np.isfinite(r).all()
            assert abs(float(p[8]) - float(p[7]) - float(p[9])) < 0.00016
            yield i, z, r, float(p[9]) * 27.211386245988
    assert len(seen) == 133885


if __name__ == "__main__":
    rows = []
    counts = Counter()
    for i, z, r, y in read9(sys.argv[1]):
        h = len(z) - z.count("H")
        counts[h] += 1
        if h <= 7:
            rows.append([i, z, r.tolist(), y])
    print(counts)
    rng = np.random.default_rng(71)
    for size, n, name in [(6, 600, "small"), (7, 100, "large")]:
        a = [x for x in rows if (len(x[1]) - x[1].count("H") <= 6) == (size == 6)]
        json.dump(
            [a[j] for j in rng.permutation(len(a))[:n]], open(name + ".json", "w")
        )
