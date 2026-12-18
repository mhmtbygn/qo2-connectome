import unittest,numpy as np
from qo2_model import gap_attribution
class Revision(unittest.TestCase):
 def test_crossing(self):
  e=np.array([-2.,-1.,1.,2.]);M=np.array([np.diag([1.7,0.,0.,0.])]);c=np.ones((3,1))
  self.assertGreater(abs(gap_attribution(e,M,2,c,adaptive=False)[2]),1e-6)
  self.assertLess(abs(gap_attribution(e,M,2,c)[2]),1e-6)
 def test_records(self):
  import pandas as pd
  a=pd.read_csv('matched.csv').query("model=='full'").set_index('id')
  b=pd.read_csv('pilot.csv').query("method=='check'").set_index('id').loc[a.index]
  self.assertEqual(len(a),150)
  self.assertLess(a.after.max(),1e-6)
  np.testing.assert_allclose(a.gap,b.gaperr,atol=1e-4)
  np.testing.assert_allclose(a.fock,b.fock,atol=.01)
