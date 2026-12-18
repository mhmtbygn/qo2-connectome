"""Fit and evaluation stages of the matched larger-basis study (called by qo2_basis.py)."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import json, time
from pathlib import Path
from collections import Counter
from multiprocessing import Pool
import numpy as np
import pandas as pd
import qo2_model as qm
import qo2_physics as ph
from omni import dictionary

HERE = Path(__file__).resolve().parent
RES = HERE / 'qo2_results' / 'basis'
GRID = dict(ridge=[1e-4, 1e-3, 1e-2, 1e-1], front=[0.0, 0.1, 0.3, 1.0], lam=[0.0, 1.0, 10.0, 100.0])


def formula(z):
    c = Counter(z)
    return ''.join(f'{k}{c[k]}' for k in sorted(c))


def tag(basis, xc):
    return f"{xc.lower()}_{basis.replace('(', '').replace(')', '')}"


def load(out, t, i):
    return qm.load_ref(out / f'{t}_{i}.npz')


def two_build_pred(f):
    n, e = f['n'], f['e']
    return np.diag(e), np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)])


def evaluate(f, F, D):
    m = qm.metrics(f, F, D)
    m['gap_ae'] = abs(m['gap'] - m['ref_gap'])
    return m


def fit_stage(plan, out, basis, xc):
    t = tag(basis, xc)
    ids = plan['train']
    form = {}
    stats, feats = {}, {}
    rng = np.random.default_rng(7)
    for i in ids:
        d = load(out, 'train', i)
        form[i] = formula(d['z'])
    forms = sorted(set(form.values()))
    rng.shuffle(forms)
    val_forms, cnt = set(), 0
    for fo in forms:  # formula-grouped 20 % validation split
        if cnt >= 0.2 * len(ids):
            break
        val_forms.add(fo); cnt += sum(1 for i in ids if form[i] == fo)
    val = [i for i in ids if form[i] in val_forms]
    tr = [i for i in ids if form[i] not in val_forms]
    for i in ids:
        f, st = qm.featurize(load(out, 'train', i))
        stats[i] = st
        if i in val:
            feats[i] = f
    S_tr = qm.StatSum([stats[i] for i in tr])
    base = pd.DataFrame([evaluate(feats[i], *two_build_pred(feats[i])) for i in val]).mean()
    rows = []
    for r in GRID['ridge']:
        for fr in GRID['front']:
            for lam in GRID['lam']:
                c = S_tr.fit(ridge=r, front=fr, lam=lam)
                m = pd.DataFrame([evaluate(feats[i], *qm.predict(feats[i]['e'], feats[i]['M'], feats[i]['n'], c)) for i in val]).mean()
                rows.append(dict(ridge=r, front=fr, lam=lam, gap_ae=m.gap_ae, density=m.density, fock=m.matrix,
                                 score=m.gap_ae / base.gap_ae + m.density / base.density + m.matrix / base.matrix))
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / f'grid_{t}.csv', index=False)
    best = grid.loc[grid.score.idxmin()]
    bestd = grid[grid.lam == 0].loc[lambda g: g.density.idxmin()]
    S_all = qm.StatSum([stats[i] for i in ids])
    c_qo2 = S_all.fit(ridge=best.ridge, front=best.front, lam=best.lam)
    c_qo2d = S_all.fit(ridge=bestd.ridge, front=bestd.front, lam=0.0)
    # linear extrapolation F = B + alpha (B - A), alpha by least squares on all training entries
    num = den = 0.0
    for i in ids:
        d = load(out, 'train', i)
        U = d['B'] - d['A']
        num += np.sum(U * (d['T'] - d['B'])); den += np.sum(U * U)
    alpha = num / den
    np.savez(RES / f'weights_{t}.npz', qo2=c_qo2, qo2d=c_qo2d, alpha=alpha)
    info = dict(basis=basis, xc=xc, n_train=len(ids), n_fit=len(tr), n_val=len(val), n_val_formulas=len(val_forms),
                qo2=best[['ridge', 'front', 'lam']].to_dict(), qo2d=bestd[['ridge', 'front', 'lam']].to_dict(),
                alpha=alpha, val_two_build=base[['gap_ae', 'density', 'matrix']].to_dict(),
                val_best=best[['gap_ae', 'density', 'fock', 'score']].to_dict())
    json.dump(info, open(RES / f'fit_{t}.json', 'w'), indent=1)
    print(json.dumps(info, indent=1))


def infer(d, c):
    """Inference only: eigenbasis of B, dictionary, projection, prediction (timed)."""
    t0 = time.perf_counter()
    n = d['n']
    e, u = np.linalg.eigh(qm.sym(d['B']))
    M = u.T @ dictionary(d['A'], d['B'], d['ids'], d['z'], d['r'], n) @ u
    F, D = qm.predict(e, M, n, c)
    return u @ F @ u.T, u @ D @ u.T, time.perf_counter() - t0


def eval_one(job):
    path, wfile, basis, xc, newton = job
    try:
        from qo2_basis import make_mf
        d = qm.load_ref(path)
        w = np.load(wfile)
        sto = np.load(HERE / 'qo2_weights.npz')['qo2']
        n = d['n']
        f, _ = qm.featurize(d)
        u = f['u']
        z, r = d['z'], d['r']
        t0 = time.perf_counter()
        mf, X, Y, n2, ids = make_mf(z, r, basis, xc)
        assert n2 == n
        build = ph.Builder(mf, X, Y)
        build(d['D'])  # integral setup; excluded from solver timings
        t_setup = time.perf_counter() - t0
        build.calls = 0; build.t = 0.0
        Eref = float(d['E'])
        preds = {}
        Fb, Db = two_build_pred(f)
        preds['two_build'] = (u @ Fb @ u.T, u @ Db @ u.T)
        a = float(w['alpha'])
        Fl = d['B'] + a * (d['B'] - d['A'])
        preds['lin_extrap'] = (Fl, ph.aufbau(Fl, n)[0])
        for name, c in [('sto3g_transfer', sto), ('qo2d', w['qo2d']), ('qo2', w['qo2'])]:
            F, D, tm = infer(d, c)
            preds[name] = (F, D)
            if name == 'qo2':
                t_model = tm
        rows = []
        for name, (F, D) in preds.items():
            m = evaluate(f, u.T @ F @ u, u.T @ D @ u)
            diag, G, E = ph.diagnostics(build, F, D, n, Eref, d['D'],
                                        newton=newton and name == 'qo2', mf=mf)
            rows.append(dict(id=os.path.basename(path)[:-4], model=name, nao=len(u), **m, **diag))
        D0 = Y @ mf.get_init_guess(key='minao') @ Y
        Fq, Dq = preds['qo2']
        sv = ph.solver_variants(build, n, D0, d['A'], d['B'], Dq, Fq, t_model, Eref)
        srows = [dict(id=os.path.basename(path)[:-4], variant=k, nao=len(u), t_model=t_model,
                      t_setup=t_setup, t_build=build.t / max(build.calls, 1), **v) for k, v in sv.items()]
        return rows, srows, None
    except Exception as exc:
        import traceback
        return [], [], f'{path}: {exc}\n{traceback.format_exc()}'


def eval_stage(plan, out, basis, xc, nproc, limit=0, newton=True):
    t = tag(basis, xc)
    wfile = RES / f'weights_{t}.npz'
    jobs = [(str(out / f'{s}_{i}.npz'), str(wfile), basis, xc, newton and k % 4 == 0) for s in ['test8', 'test9'] for k, i in enumerate(plan[s])]
    if limit:
        jobs = jobs[:limit]
    rows, srows, errs = [], [], []
    t0 = time.time()
    with Pool(nproc) as p:
        for k, (r, s, e) in enumerate(p.imap_unordered(eval_one, jobs)):
            rows += r; srows += s
            if e:
                errs.append(e); print(e, flush=True)
            if k % 20 == 0:
                print(k, len(jobs), round(time.time() - t0), flush=True)
    sfx = '_smoke' if limit else ''
    pd.DataFrame(rows).to_csv(RES / f'test_{t}{sfx}.csv', index=False)
    pd.DataFrame(srows).to_csv(RES / f'solver_{t}{sfx}.csv', index=False)
    json.dump(errs, open(RES / f'errors_{t}{sfx}.json', 'w'))
    json.dump(dict(seconds=time.time() - t0, molecules=len(jobs), errors=len(errs)), open(RES / f'eval_time_{t}{sfx}.json', 'w'))
    print('done', len(rows), len(srows), 'errors', len(errs), round(time.time() - t0), 's')
