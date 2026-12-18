"""Read the original QM9 and QM7 archives, re-create the sampling of qo2_manifest.json and the
reference job list, and write the SCF experiment plan.

usage: python qo2_prepare.py UPLOAD_DIR WORKDIR
UPLOAD_DIR holds dsgdb9nsd.xyz.tar.bz2 (QM9, Figshare 10.6084/m9.figshare.978904) and qm7.mat
(quantum-machine.org). The QM9 exclusion list `exclusion` of the dataset authors is in this folder.
"""
import sys, json, pickle
from pathlib import Path
import numpy as np
import scipy.io as sio
from data import read9

BOHR = 0.529177210903
HERE = Path(__file__).resolve().parent


def main(upload, work):
    upload, work = Path(upload), Path(work)
    work.mkdir(parents=True, exist_ok=True); (work / 'refs').mkdir(exist_ok=True)
    rows = list(read9(upload))
    pickle.dump(rows, open(work / 'qm9_rows.pkl', 'wb'))
    q7 = sio.loadmat(upload / 'qm7.mat')
    sym = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 16: 'S'}
    q7rows = []
    for j, (zz, rr, tt) in enumerate(zip(q7['Z'], q7['R'], q7['T'].ravel())):
        m = zz > 0
        q7rows.append((j, ''.join(sym[int(a)] for a in zz[m]), rr[m] * BOHR, float(tt)))
    pickle.dump(q7rows, open(work / 'qm7_rows.pkl', 'wb'))
    # sampling exactly as in the study (seed 20261215)
    small = json.load(open(HERE / 'small.json')); large = json.load(open(HERE / 'large.json')); extra = json.load(open(HERE / 'extra.json'))
    used_old = {r[0] for r in small + large + extra}
    ha = lambda z: len(z) - z.count('H')
    rng = np.random.default_rng(20261215)
    dev = [r for r in rows if ha(r[1]) <= 7]
    p8 = [r for r in rows if ha(r[1]) == 8 and r[0] not in used_old]
    p9 = [r for r in rows if ha(r[1]) == 9]
    t8 = [p8[k] for k in rng.permutation(len(p8))[:1000]]
    t9 = [p9[k] for k in rng.permutation(len(p9))[:1000]]
    q7ok = [r for r in q7rows if 'S' not in r[1]]
    tq7 = [q7ok[k] for k in rng.permutation(len(q7ok))[:1000]]
    byid = {r[0]: r for r in rows}
    old8 = [byid[r[0]] for r in extra]
    man = {k: [int(r[0]) for r in v] for k, v in dict(dev=dev, t8=t8, t9=t9, q7=tq7, old8=old8).items()}
    ref = json.load(open(HERE / 'qo2_manifest.json'))
    assert man == ref, 'sampling does not reproduce qo2_manifest.json'
    jobs, seen = [], set()
    for tag, v in [('dev', dev), ('t8', t8), ('t9', t9), ('q7', tq7), ('old8', old8)]:
        src = 'q7' if tag == 'q7' else 'qm9'
        for i, z, r, _ in v:
            if (src, i) not in seen:
                seen.add((src, i)); jobs.append((src, int(i), z, np.asarray(r), str(work / 'refs')))
    jobs.sort(key=lambda j: -len(j[2]))
    pickle.dump(jobs, open(work / 'jobs.pkl', 'wb'))
    rs = np.random.default_rng(99)
    plan = {'t9': [int(x) for x in rs.permutation(man['t9'])[:500]], 't8': [int(x) for x in rs.permutation(man['t8'])[:250]], 'q7': [int(x) for x in rs.permutation(man['q7'])[:250]]}
    json.dump(plan, open(work / 'scf_plan.json', 'w'))
    print('QM9 rows', len(rows), '| QM7 rows', len(q7rows), '| jobs', len(jobs), '| manifest reproduced')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
