import unittest,numpy as np
from final_audit import shift_gap
class FinalChecks(unittest.TestCase):
 def test_gap_calibration(self):
  F=np.diag([-2.,-1.,1.,3.]);D=np.diag([2.,2.,0.,0.]);G=shift_gap(F,D,.5)
  from qo2_model import EV
  self.assertAlmostEqual((np.linalg.eigvalsh(G)[2]-np.linalg.eigvalsh(G)[1]-2)*EV,.5)
  np.testing.assert_allclose(G@D,D@G);np.testing.assert_allclose(D@D,2*D)
 def test_gap_floor(self):
  F=np.diag([-1.,1.]);D=np.diag([2.,0.]);G=shift_gap(F,D,-1000)
  self.assertGreater(np.diff(np.linalg.eigvalsh(G))[0],0)
 def test_density_quadrature_equivalence(self):
  from scipy.linalg import expm
  from omni import density_xai
  rng=np.random.default_rng(42);a=rng.normal(size=(4,8,8));terms=(a-a.transpose(0,2,1))*.02;K=terms.sum(0)
  x,w=np.polynomial.legendre.leggauss(32);old=np.zeros_like(terms)
  for t,wt in zip((x+1)/2,w/2):
   R=expm(t*K);D=2*R[:,:3]@R[:,:3].T;old+=wt*(terms@D-D@terms)
  np.testing.assert_allclose(density_xai(K,terms,3),old,atol=1e-14)
