import unittest, itertools, numpy as np
from scipy.linalg import expm, block_diag
from omni import *
class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(8); self.ids=np.array([0,0,1,2,3,3]); self.V=sym(self.rng.normal(size=(6,6)))*(self.ids[:,None]!=self.ids)
    def test_fourth_paths(self):
        V=self.V; ids=self.ids; out=np.zeros((3,6,6)); blocks=[np.flatnonzero(ids==i) for i in range(4)]
        for a,b,c,d in itertools.product(range(4),repeat=4):
            if a==b or b==c or c==d or d==a: continue
            I,J,K,L=[blocks[x] for x in (a,b,c,d)]; out[len({a,b,c,d})-2][np.ix_(I,I)]+=V[np.ix_(I,J)]@V[np.ix_(J,K)]@V[np.ix_(K,L)]@V[np.ix_(L,I)]
        np.testing.assert_allclose(fourth_paths(V,ids),out,atol=1e-12)
    def test_rotation(self):
        K=np.zeros((6,6)); K[3:,:3]=self.rng.normal(size=(3,3))*.2; K[:3,3:]=-K[3:,:3].T; R=expm(K); T=R@np.diag(np.arange(6.))@R.T
        np.testing.assert_allclose(target_rotation(np.eye(6),T,3),K,atol=1e-12)
    def test_covariance(self):
        A=self.V+np.diag(np.arange(6.)); B=A+.2*self.V; z='HCCC'; xyz=self.rng.normal(size=(4,3)); O=block_diag(*[np.linalg.qr(self.rng.normal(size=(k,k)))[0] for k in [2,1,1,2]])
        M=dictionary(A,B,self.ids,z,xyz,3); M1=dictionary(O@A@O.T,O@B@O.T,self.ids,z,xyz,3); np.testing.assert_allclose(M1,O@M@O.T,atol=1e-10)
        p=np.array([5,4,3,2,1,0]); np.testing.assert_allclose(dictionary(A[np.ix_(p,p)],B[np.ix_(p,p)],self.ids[p],z,xyz,3),M[:,p][:,:,p],atol=1e-10)
    def test_physics_xai(self):
        M=np.stack([self.V,sym(self.rng.normal(size=(6,6)))]); c=self.rng.normal(size=(3,2))*.1; F,D,K,H,_=predict(np.arange(6.),M,3,c,True); _,P=state(F,3); np.testing.assert_allclose(D,2*P,atol=1e-10); np.testing.assert_allclose(D@D,2*D,atol=1e-10)
        terms=np.zeros_like(M); terms[:,3:,:3]=c[2,:,None,None]*M[:,3:,:3]; terms[:,:3,3:]=-terms[:,3:,:3].transpose(0,2,1); np.testing.assert_allclose(density_xai(K,terms,3).sum(0),D-np.diag([2,2,2,0,0,0]),atol=1e-10)
    def test_resolvent(self):
        H=self.V; z=2+5j; G,b,k,ok=resolvent_walk(H,self.ids,z); self.assertTrue(ok); self.assertLessEqual(np.linalg.norm(np.linalg.inv(z*np.eye(6)-H)-G,2),b+1e-12)
    def test_mobius(self):
        H=self.V.copy(); H[:2,2:]=0; H[2:,:2]=0; inc=mobius_resolvent(H,self.ids,2j); np.testing.assert_allclose(sum(inc.values()),np.linalg.inv(2j*np.eye(6)-H),atol=1e-12); np.testing.assert_allclose(inc[(0,1,2,3)],0,atol=1e-12)
    def test_shadow(self):
        H=np.array([[0,1,0,1],[1,0,1,0],[0,1,0,1],[1,0,1,0]],float); J=H.copy();J[0,3]=J[3,0]=-1; self.assertAlmostEqual(np.trace(fourth_paths(H,np.arange(4))[2]),8); self.assertAlmostEqual(np.trace(fourth_paths(J,np.arange(4))[2]),-8); np.testing.assert_allclose(np.linalg.eigvalsh(J),np.array([-1,-1,1,1])*np.sqrt(2))
if __name__=='__main__': unittest.main(verbosity=2)
