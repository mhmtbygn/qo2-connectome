"""Featurize every reference: per-molecule dictionary in the B eigenbasis (saved for
evaluation) and the sufficient statistics used by the ridge fits."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, pickle
from pathlib import Path
import numpy as np
import qo2_model as qm


def one(args):
    ref, out = args
    try:
        d = qm.load_ref(ref)
        if not bool(d['ok']):
            return ref, None, 'unconverged'
        feat, st = qm.featurize(d)
        if not Path(out).exists():
            np.savez(out, **{k: v for k, v in feat.items()}, E=d['E'], k=d['k'], t=d['t'], r=d['r'])
        return ref, st, 'ok'
    except Exception as exc:
        return ref, None, f'error: {exc}'


if __name__ == '__main__':
    from multiprocessing import Pool
    W = Path(sys.argv[1])
    man = json.load(open(Path(__file__).with_name('qo2_manifest.json')))
    (W / 'feat').mkdir(exist_ok=True)
    jobs = []
    for tag, ids in man.items():
        src = 'q7' if tag == 'q7' else 'qm9'
        for i in ids:
            jobs.append((str(W / 'refs' / f'{src}_{i}.npz'), str(W / 'feat' / f'{src}_{i}.npz')))
    jobs = list(dict.fromkeys(jobs))
    stats, status = {}, {}
    with Pool(2) as p:
        for k, (ref, st, s) in enumerate(p.imap_unordered(one, jobs, chunksize=8)):
            status[ref] = s
            if st is not None:
                stats[Path(ref).stem] = st
            if k % 1000 == 0:
                print(k, flush=True)
    pickle.dump(stats, open(W / 'stats.pkl', 'wb'))
    json.dump(status, open(W / 'feat_status.json', 'w'))
    from collections import Counter
    print(Counter(v.split(':')[0] for v in status.values()))
