"""Unit tests for the ULTIMATE revision (run: python -m unittest test_ultimate -v)."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import unittest, json, glob
from pathlib import Path
import numpy as np
import qo2_model as qm
import qo2_physics as ph
from omni import dictionary

HERE = Path(__file__).resolve().parent


def bundled_reference():
    """A reference from the bundled 850-molecule cache (same format as qo2_engine)."""
    geo = {}
    for name in ['small.json', 'extra.json', 'large.json']:
        with open(HERE / name) as fh:
            geo.update({r[0]: r for r in json.load(fh)})
    i = sorted(int(Path(f).stem) for f in glob.glob(str(HERE / 'cache' / '*.npz')) if int(Path(f).stem) in geo)[0]
    with np.load(HERE / 'cache' / f'{i}.npz') as f:
        d = {k: f[k] for k in f.files}
    d['n'] = int(d['n']); d['z'] = geo[i][1]; d['r'] = np.asarray(geo[i][2], float)
    return d


def water():
    from pyscf import gto, scf
    return gto.M(atom='O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467', basis='sto-3g', verbose=0)


class TestUltimate(unittest.TestCase):
    def test_projection_matmul_equals_einsum(self):
        d = bundled_reference()
        e, u = np.linalg.eigh(qm.sym(d['B']))
        Md = dictionary(d['A'], d['B'], d['ids'], d['z'], d['r'], d['n'])
        np.testing.assert_allclose(u.T @ Md @ u, np.einsum('ai,kab,bj->kij', u, Md, u), atol=1e-12)

    def test_dictionary_identities(self):
        d = bundled_reference()
        M = dictionary(d['A'], d['B'], d['ids'], d['z'], d['r'], d['n'])
        self.assertLess(np.linalg.norm(M[16]), 1e-14)                                   # term 17 vanishes
        np.testing.assert_allclose(M[2] + M[4] + M[6] + M[8] + M[10], M[0], atol=1e-13)   # local element channels
        np.testing.assert_allclose(M[3] + M[5] + M[7] + M[9] + M[11], 2 * M[1], atol=1e-13)  # off-site channels
        np.testing.assert_allclose(M[41] + M[42], M[0] + M[1], atol=1e-13)                # distance split
        X = M.reshape(44, -1)
        s = np.linalg.svd(X, compute_uv=False)
        self.assertLessEqual(int(np.sum(s / s[0] > 1e-10)), 40)  # 40 over the pooled data; fewer for one molecule

    def test_davis_kahan_bound(self):
        rng = np.random.default_rng(5)
        for _ in range(200):
            N, n = 12, 4
            G = qm.sym(rng.normal(size=(N, N))) + np.diag(np.r_[np.full(n, -4.0), np.zeros(N - n)])
            _, v = np.linalg.eigh(G)
            Q, _ = np.linalg.qr(v[:, :n] + 0.2 * rng.normal(size=(N, n)))
            P = Q @ Q.T
            ritz = np.linalg.eigvalsh(Q.T @ G @ Q)
            lam = np.linalg.eigvalsh(G)
            delta = lam[n] - ritz.max()
            if delta <= 0:
                continue
            bound = np.linalg.norm((np.eye(N) - P) @ G @ P) / delta
            true = np.linalg.norm(np.sin(ph.principal_angles(2 * P, 2 * v[:, :n] @ v[:, :n].T, n)))
            self.assertLessEqual(true, bound + 1e-12)

    def test_calibration_shift(self):
        from qo2_calibration import shifted
        rng = np.random.default_rng(1)
        e = np.sort(rng.normal(size=8)); n = 3
        F = np.diag(e); D = np.diag(np.r_[np.full(n, 2.), np.zeros(5)])
        G = shifted(F, D, n, 0.5)
        w = np.linalg.eigvalsh(G)
        self.assertAlmostEqual((w[n] - w[n - 1] - (e[n] - e[n - 1])) * qm.EV, 0.5, places=10)
        np.testing.assert_allclose(G @ D, D @ G, atol=1e-14)

    def test_instrumented_diis_matches_pyscf(self):
        from pyscf import scf
        import qo2_engine as qe
        m = water()
        mf = scf.RHF(m); mf.conv_tol = 1e-9; E = mf.kernel()
        mf2, X, Y, n, ids = qe.setup(['O', 'H', 'H'], m.atom_coords() * 0.529177210903, 'sto-3g')
        b = ph.Builder(mf2, X, Y)
        D0 = Y @ mf2.get_init_guess(key='minao') @ Y
        r = ph.scf(b, n, D0)
        self.assertTrue(r['conv'])
        self.assertAlmostEqual(r['E'], E, places=8)
        self.assertEqual(b.calls, mf.cycles + 1)

    def test_physical_residuals_vanish_at_convergence(self):
        from pyscf import scf
        import qo2_engine as qe
        m = water()
        mf2, X, Y, n, ids = qe.setup(['O', 'H', 'H'], m.atom_coords() * 0.529177210903, 'sto-3g')
        E = mf2.kernel(); D = Y @ mf2.make_rdm1() @ Y
        b = ph.Builder(mf2, X, Y)
        G, _ = b(D)
        out, _, _ = ph.diagnostics(b, G, D, n, E, D)
        self.assertLess(out['comm'], 1e-4)
        self.assertLess(abs(out['dE_mEh']), 1e-6)
        self.assertTrue(out['dk_holds'])

    def test_basis_plan_is_seeded(self):
        from qo2_basis import make_plan
        a, b = make_plan(600, 200), make_plan(600, 200)
        self.assertEqual(a, b)
        man = json.load(open(HERE / 'qo2_manifest.json'))
        self.assertTrue(set(a['train']) <= set(man['dev']))
        self.assertFalse(set(a['test8'] + a['test9']) & set(man['dev']))

    def test_prediction_cli(self):
        import subprocess, sys, tempfile
        with tempfile.TemporaryDirectory() as tmp:
            xyz = Path(tmp) / 'w.xyz'
            xyz.write_text('3\nwater\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n')
            out = Path(tmp) / 'p.npz'
            subprocess.run([sys.executable, str(HERE / 'predict_qo2.py'), '--xyz', str(xyz), '--out', str(out)], check=True, capture_output=True)
            d = np.load(out)
            self.assertAlmostEqual(np.trace(d['D']), 10.0, places=10)
            np.testing.assert_allclose(d['D'] @ d['D'], 2 * d['D'], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
