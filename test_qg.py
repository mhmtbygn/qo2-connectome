import unittest
import numpy as np
from sector import root, motifs, sectors, state, ev
from lite import features


class Verification(unittest.TestCase):
    def test_root(self):
        with self.assertRaises(ValueError):
            root(np.diag([1.0, 1e-12]))

    def test_metric(self):
        X, Y = root(np.array([[1.0, 0.3], [0.3, 1.0]]))
        np.testing.assert_allclose(X @ Y, np.eye(2), atol=1e-12)

    def test_sector(self):
        B = np.diag([-1.0, -0.3, 1.0, 1.0])
        M = motifs(0.9 * B, B, np.arange(4), "HHHH")
        S = sectors(B, 2, M)
        np.testing.assert_allclose(S[:26] + S[26:52] + S[52:], M)
        np.testing.assert_allclose(S, S.transpose(0, 2, 1))

    def test_scalar(self):
        r = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
        np.testing.assert_allclose(features("OHH", r), features("HHO", r[::-1] + 1))

    def test_gap(self):
        g, P = state(np.diag([-2.0, -0.5, 0.3]), 2)
        self.assertAlmostEqual(g, 0.8 * ev)
        np.testing.assert_allclose(P @ P, 2 * P)
