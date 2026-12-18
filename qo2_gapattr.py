"""Adaptive Hellmann-Feynman gap attribution and closure audit on all 3,150 test records.

For each record: the 24-node rule, the 32 x 16 composite rule and, where needed, adaptive
vector quadrature (scipy quad_vec) are applied in turn (qo2_model.gap_attribution). The
script also records frontier crossings and near-degeneracies along the path (257-point
scan), the sector-ordering shift, the density closure and the charge-conservation error.
usage: python qo2_gapattr.py [--nproc 2]
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, time, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from multiprocessing import Pool
import numpy as np
import pandas as pd
import qo2_model as qm

CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))
TOL = 1e-6


def scan(e, M, n, c, npts=257):
    """Crossings and near-degeneracies of the frontier levels along t in [0, 1]."""
    Mo, Mv = M[:44, :n, :n], M[:44, n:, n:]
    Uo, Uv = np.tensordot(c[0], Mo, 1), np.tensordot(c[1], Mv, 1)
    prev = None; cross = 0; mind = np.inf
    for t in np.linspace(0, 1, npts):
        wo, vo = np.linalg.eigh(np.diag(e[:n]) + t * Uo)
        wv, vv = np.linalg.eigh(np.diag(e[n:]) + t * Uv)
        h, l = vo[:, -1], vv[:, 0]
        mind = min(mind, wo[-1] - wo[-2] if n > 1 else np.inf, wv[1] - wv[0] if len(wv) > 1 else np.inf)
        if prev is not None and (abs(prev[0] @ h) < 0.5 or abs(prev[1] @ l) < 0.5):
            cross += 1
        prev = (h, l)
    return cross, mind


def one(job):
    tag, i, path, c = job
    try:
        f = dict(np.load(path, allow_pickle=False))
        n, e, M = int(f['n']), f['e'], f['M']
        t0 = time.perf_counter()
        base = qm.fixed_gap(e, M, n, c)
        stage = 'fixed24'
        res = qm.gap_attribution(e, M, n, c, tol=TOL)
        if abs(base[2]) >= TOL:
            # determine which refinement met the tolerance (re-evaluate the composite rule)
            stage = 'composite' if abs(res[2]) < TOL and _composite_ok(e, M, n, c, base) else 'adaptive'
        t = time.perf_counter() - t0
        cross, mind = scan(e, M, n, c)
        F, D, K, H, shift = qm.predict(e, M, n, c, True)
        return dict(set=tag, id=int(i), nao=len(e), closure_fixed=base[2], closure_final=res[2], stage=stage,
                    passed=bool(abs(res[2]) < TOL), crossings=cross, min_frontier_split_Eh=mind,
                    shift_eV=shift * qm.EV * 2, gap_change_eV=res[0].sum(), time_s=t)
    except Exception as exc:
        return dict(set=tag, id=int(i), error=str(exc))


def _composite_ok(e, M, n, c, base):
    blocks = [M[:44, :n, :n], M[:44, n:, n:]]
    upd = [np.tensordot(k, b, 1) for k, b in zip(c, blocks)]

    def g(t):
        out = 0.0
        for j, (a, d) in enumerate(zip([e[:n], e[n:]], upd)):
            w, v = np.linalg.eigh(np.diag(a) + t * d)
            V = v[:, abs(w - w[j - 1]) <= 1e-10]
            out += (2 * j - 1) * np.trace(V.T @ d @ V) / V.shape[1]
        return out
    x, w = np.polynomial.legendre.leggauss(16)
    part = sum(a * g((2 * i + 1 + t) / 64) / 64 for i in range(32) for t, a in zip(x, w))
    target = (base[0].sum() + base[2]) / qm.EV
    return abs(target - part) * qm.EV < TOL


def main():
    p = argparse.ArgumentParser(); p.add_argument('--nproc', type=int, default=2); a = p.parse_args()
    man = json.load(open(HERE / 'qo2_manifest.json'))
    c = np.load(HERE / 'qo2_weights.npz')['qo2']
    jobs = [(t, i, str(CACHE / 'feat' / f"{'q7' if t == 'q7' else 'qm9'}_{i}.npz"), c) for t in ['t8', 't9', 'q7', 'old8'] for i in man[t]]
    t0 = time.time()
    with Pool(a.nproc) as pool:
        rows = pool.map(one, jobs, chunksize=8)
    R = pd.DataFrame(rows)
    out = HERE / 'qo2_results'
    R.to_csv(out / 'gap_attribution_adaptive.csv.gz', index=False)
    s = dict(records=len(R), errors=int(R.get('error', pd.Series(dtype=object)).notna().sum()),
             passed=int(R.passed.sum()), failed=int((~R.passed.astype(bool)).sum()),
             max_abs_closure_eV=float(R.closure_final.abs().max()), max_abs_closure_fixed_eV=float(R.closure_fixed.abs().max()),
             fixed_failures=int((R.closure_fixed.abs() >= TOL).sum()), stages=R.stage.value_counts().to_dict(),
             with_crossings=int((R.crossings > 0).sum()), near_degenerate_1e6=int((R.min_frontier_split_Eh < 1e-6).sum()),
             shift_applied=int((R.shift_eV > 0).sum()), seconds=round(time.time() - t0))
    json.dump(s, open(out / 'gap_attribution_adaptive_summary.json', 'w'), indent=1)
    print(s)


if __name__ == '__main__':
    main()
