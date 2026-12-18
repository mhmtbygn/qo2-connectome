"""Unit tests for the QO2 additions (run: python -m unittest test_qo2 -v)."""
import unittest, itertools
import numpy as np
from scipy.linalg import expm
import qo2_model as qm
from omni import density_xai


def rand_sym(rng, n):
    return qm.sym(rng.normal(size=(n, n)))


class TestQO2(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def test_fast_return_partition_matches_enumeration(self):
        for na in [3, 5, 7]:
            sizes = self.rng.integers(1, 5, size=na)
            ids = np.repeat(np.arange(na), sizes)
            V = rand_sym(self.rng, len(ids)) * (ids[:, None] != ids)
            blocks = [np.flatnonzero(ids == i) for i in range(na)]
            ref = np.zeros((3, len(ids), len(ids)))
            for a, b, c, d in itertools.product(range(na), repeat=4):
                if a == b or b == c or c == d or d == a:
                    continue
                I, J, K, L = [blocks[x] for x in (a, b, c, d)]
                ref[len({a, b, c, d}) - 2][np.ix_(I, I)] += V[np.ix_(I, J)] @ V[np.ix_(J, K)] @ V[np.ix_(K, L)] @ V[np.ix_(L, I)]
            np.testing.assert_allclose(qm.fourth_paths_fast(V, ids), ref, atol=1e-11)
            np.testing.assert_allclose(qm.fourth_paths_fast(V, ids), qm._fourth_paths_loop(V, ids), atol=1e-11)

    def _model(self, N=10, n=4, p=5):
        e = np.sort(self.rng.normal(size=N)) * 2
        e[:n] -= 3
        M = np.stack([rand_sym(self.rng, N) for _ in range(p)])
        c = self.rng.normal(size=(3, p)) * 0.03
        return e, M, n, c

    def test_admissibility(self):
        e, M, n, c = self._model()
        F, D, K, H, shift = qm.predict(e, M, n, c, True)
        np.testing.assert_allclose(np.trace(D), 2 * n, atol=1e-12)
        np.testing.assert_allclose(D @ D, 2 * D, atol=1e-12)
        np.testing.assert_allclose(F @ D, D @ F, atol=1e-12)
        w, v = np.linalg.eigh(F)
        np.testing.assert_allclose(2 * v[:, :n] @ v[:, :n].T, D, atol=1e-10)

    def test_density_and_charge_closure(self):
        e, M, n, c = self._model()
        F, D, K, H, shift = qm.predict(e, M, n, c, True)
        Phi = density_xai(K, qm.generator_terms(c, M, n), n)
        D0 = np.diag(np.r_[np.full(n, 2.), np.zeros(len(e) - n)])
        np.testing.assert_allclose(Phi.sum(0), D - D0, atol=1e-12)
        u = np.linalg.qr(self.rng.normal(size=(len(e), len(e))))[0]
        ids = np.repeat(np.arange(5), 2)
        q = qm.charge_attribution(Phi, u, ids)
        np.testing.assert_allclose(q.sum(1), 0, atol=1e-12)

    def test_gap_attribution_closure_simple_frontier(self):
        e, M, n, c = self._model()
        contrib, shift, closure = qm.gap_attribution(e, M, n, c * 0.3)
        self.assertLess(abs(closure), 1e-8)

    def test_fock_consistent_first_order(self):
        """Proposition 2: first-order Fock and density errors of a generator error at K* = 0."""
        N, n = 8, 3
        e = np.sort(self.rng.normal(size=N)) * 3
        dK = np.zeros((N, N)); dK[n:, :n] = self.rng.normal(size=(N - n, n)) * 1e-5; dK[:n, n:] = -dK[n:, :n].T
        R = expm(dK)
        F = R @ np.diag(e) @ R.T
        D = 2 * R[:, :n] @ R[:, :n].T
        pred_F = 2 * np.sum(((e[n:, None] - e[None, :n]) ** 2) * dK[n:, :n] ** 2)
        pred_D = 8 * np.sum(dK[n:, :n] ** 2)
        np.testing.assert_allclose(np.sum((F - np.diag(e)) ** 2), pred_F, rtol=1e-4)
        np.testing.assert_allclose(np.sum((D - np.diag(np.r_[np.full(n, 2.), np.zeros(N - n)])) ** 2), pred_D, rtol=1e-4)

    def test_rotation_consistent_target_is_optimal(self):
        """For fixed R, the block-diagonal part of R^T T R minimises ||R H R^T - T|| over sector-block-diagonal H."""
        N, n = 7, 3
        T = rand_sym(self.rng, N)
        K = np.zeros((N, N)); K[n:, :n] = self.rng.normal(size=(N - n, n)) * 0.2; K[:n, n:] = -K[n:, :n].T
        R = expm(K)
        S = R.T @ T @ R
        Hopt = np.zeros_like(S); Hopt[:n, :n] = S[:n, :n]; Hopt[n:, n:] = S[n:, n:]
        best = np.linalg.norm(R @ Hopt @ R.T - T)
        np.testing.assert_allclose(best, np.sqrt(2) * np.linalg.norm(S[n:, :n]), rtol=1e-12)
        for _ in range(20):
            Hp = Hopt.copy()
            Hp[:n, :n] += qm.sym(self.rng.normal(size=(n, n))) * 0.01
            self.assertGreaterEqual(np.linalg.norm(R @ Hp @ R.T - T), best - 1e-12)

    def test_statsum_matches_direct_fit(self):
        p = 4
        stats = []
        for _ in range(6):
            G = [rand_sym(self.rng, p) @ rand_sym(self.rng, p) + np.eye(p) for _ in range(5)]
            stats.append(dict(occ_G=G[0], occ_b=self.rng.normal(size=p), vir_G=G[1], vir_b=self.rng.normal(size=p),
                              gen_G0=G[2], gen_b0=self.rng.normal(size=p), gen_G1=G[3], gen_b1=self.rng.normal(size=p),
                              front_X=self.rng.normal(size=(2, p)), front_y=self.rng.normal(size=2)))
        old = qm.P_TERMS
        qm.P_TERMS = p
        try:
            a = qm.fit(stats, ridge=1e-2, front=0.3, lam=0.5)
            b = qm.StatSum(stats).fit(ridge=1e-2, front=0.3, lam=0.5)
        finally:
            qm.P_TERMS = old
        np.testing.assert_allclose(a, b, atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
