"""Multi-seed retraining of the two compact equivariant networks on the matched 600/150 split,
with physical diagnostics and SCF starts on the 150 Legacy-8 test molecules.
Training protocol identical to QO2_XS/matched_phi.py and matched_qh.py (12 epochs, 38 batches,
Adam, lr 0.003, gradient clip 5, residual T-B scaled by 100); only the seed changes.
usage: python nn_seeds.py {phi|qh|qo2} SEED OUTDIR   (run with cwd = a scratch dir holding qhsource/)"""
import os, sys, time, json
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
QO2 = '/home/claude/code/QO2_XS'
sys.path.insert(0, os.getcwd()); sys.path.insert(1, QO2)
import numpy as np, pandas as pd
import qo2_model as qm, qo2_engine as qe, qo2_physics as ph

def datum(row):
    i, z, r, _ = row
    with np.load(f'{QO2}/cache/{i}.npz') as f:
        d = dict(f)
    d.update(id=i, z=z, r=np.array(r), n=int(d['n']))
    return d

def phys(d, H):
    """aufbau density of predicted operator H; physical commutator, energy excess, SCF builds from it."""
    n = d['n']
    D, _, _ = ph.aufbau(H, n)
    mf, X, Y, n2, ids = qe.setup(d['z'], d['r'])
    build = ph.Builder(mf, X, Y)
    G, E = build(D)
    comm = np.linalg.norm(G @ D - D @ G)
    dE = (E - float(d['E'])) * 1e3
    c0 = build.calls
    r = ph.scf(build, n, D, G, E)
    return dict(comm=comm, dE_mEh=dE, scf_builds=build.calls - c0 + 1 + 2, scf_conv=r['conv'], scf_Eerr=r['E'] - float(d['E']))

def metric(d, H):
    n = d['n']; e, u = np.linalg.eigh(H)
    return dict(fock=abs(H - d['T']).mean() * qm.EV * 1000, density=np.linalg.norm(2 * u[:, :n] @ u[:, :n].T - d['D']),
                gap_ae=abs(np.diff(e)[n - 1] - np.diff(np.linalg.eigvalsh(d['T']))[n - 1]) * qm.EV,
                fock_fro=np.linalg.norm(H - d['T']), fock_fro_rel=np.linalg.norm(H - d['T']) / np.linalg.norm(d['T']))

if __name__ == '__main__':
    kind, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    os.makedirs(out, exist_ok=True)
    train = [datum(x) for x in json.load(open(f'{QO2}/small.json'))]
    test = [datum(x) for x in json.load(open(f'{QO2}/extra.json'))]
    rows = []; info = dict(kind=kind, seed=seed)
    if kind == 'qo2':
        t0 = time.perf_counter()
        c = qm.fit([qm.featurize(d)[1] for d in train], ridge=.001, front=.1, lam=1.)
        info['train_s'] = time.perf_counter() - t0
        info['n_params'] = int(c.size)
        for d in test:
            t1 = time.perf_counter()
            f, _ = qm.featurize(d); F, _ = qm.predict(f['e'], f['M'], f['n'], c); H = f['u'] @ F @ f['u'].T
            tp = time.perf_counter() - t1
            rows.append(dict(id=d['id'], model='QO2-600', seed=seed, infer_s=tp, **metric(d, H), **phys(d, H)))
            rows.append(dict(id=d['id'], model='B', seed=seed, infer_s=0.0, **metric(d, d['B']), **phys(d, d['B'])))
    else:
        import torch
        torch.set_num_threads(1); torch.manual_seed(abs(seed)); rng = np.random.default_rng(abs(seed))
        if kind == 'phi':
            from phi_compact import Phi
            model = Phi(); batch = lambda rows_, m: m(rows_); name = 'Phi-compact'
        else:
            from qhsource.QHNet_models_QHNet import QHNet
            import matched_qh
            model = QHNet(hidden_size=8, bottle_hidden_size=4, num_gnn_layers=4, radius_embed_dim=16, max_radius=12)
            batch = matched_qh.batch; name = 'QHNet-small'
        info['n_params'] = int(sum(p.numel() for p in model.parameters()))
        info['n_buffers'] = int(sum(b.numel() for b in model.buffers()))
        opt = torch.optim.Adam(model.parameters(), lr=.003)
        t0 = time.perf_counter(); hist = []
        if seed < 0:  # evaluate the archived seed-42 checkpoint without training
            model.load_state_dict(torch.load(f'{QO2}/validation/' + ('phi_compact.pt' if kind == 'phi' else 'qh_compact.pt')))
        for epoch in range(12 if seed >= 0 else 0):
            losses = []
            for ind in np.array_split(rng.permutation(len(train)), 38):
                rr = [train[h] for h in ind]
                opt.zero_grad()
                pred = batch(rr, model)
                loss = torch.stack([((H - torch.tensor((x['T'] - x['B']) * 100, dtype=torch.float32)) ** 2).mean() for x, H in zip(rr, pred)]).mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); losses.append(loss.item())
            hist.append(float(np.mean(losses)))
        info['train_s'] = time.perf_counter() - t0; info['final_loss'] = hist[-1] if hist else None
        ck = f'{out}/{kind}_{seed}.pt'; torch.save(model.state_dict(), ck); info['ckpt_bytes'] = os.path.getsize(ck)
        model.eval()
        with torch.no_grad():
            for d in test:
                t1 = time.perf_counter(); Hr = batch([d], model)[0].numpy(); tp = time.perf_counter() - t1
                H = d['B'] + Hr / 100; H = (H + H.T) / 2
                rows.append(dict(id=d['id'], model=name, seed=seed, infer_s=tp, **metric(d, H), **phys(d, H)))
    pd.DataFrame(rows).to_csv(f'{out}/{kind}_{seed}.csv', index=False)
    json.dump(info, open(f'{out}/{kind}_{seed}.json', 'w'))
    print(info)
