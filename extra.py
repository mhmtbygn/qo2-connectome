from data import *
from engine import reference, Pool

if __name__ == "__main__":
    from pathlib import Path

    Path("cache").mkdir(exist_ok=True)
    a = [
        (i, s, r.tolist(), y)
        for i, s, r, y in read9(sys.argv[1])
        if len(s) - s.count("H") == 8
    ]
    rows = [a[i] for i in np.random.default_rng(551).permutation(len(a))[:150]]
    json.dump(rows, open("extra.json", "w"))
    with Pool(5) as p:
        p.map(reference, rows)
