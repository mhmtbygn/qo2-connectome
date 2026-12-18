"""Compute all RHF/STO-3G references listed in WORKDIR/jobs.pkl (two worker processes).
usage: python qo2_run_refs.py WORKDIR [NPROC]"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, pickle, time
from collections import Counter
from multiprocessing import Pool
import qo2_engine as qe

if __name__ == '__main__':
    W = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    jobs = pickle.load(open(os.path.join(W, 'jobs.pkl'), 'rb'))
    t = time.time(); out = []
    with Pool(nproc) as p:
        for k, res in enumerate(p.imap_unordered(qe.reference, jobs, chunksize=4)):
            out.append(res)
            if k % 500 == 0:
                print(k, round(time.time() - t), flush=True)
    json.dump(out, open(os.path.join(W, 'refs_status.json'), 'w'))
    print(Counter(s.split(':')[0] for _, s in out), round(time.time() - t), 's')
