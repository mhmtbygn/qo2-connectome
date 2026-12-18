"""Retrospective level transfer and one extra physical build on Legacy-8."""
import qo2_engine as eng,qo2_model as qm
import json,numpy as np,pandas as pd
from pyscf import dft
from multiprocessing import Pool
def run(job):
 (i,z,r,_),method=job
 mf,X,Y,n,ids=eng.setup(z,r)
 if method=='B3LYP':
  mf=dft.RKS(mf.mol)
  mf.xc='b3lyp'
  mf.grids.level=1
  mf.conv_tol=1e-9
  mf.chkfile=None
 A,B=eng.two_builds(mf,X,n)
 mf.kernel()
 assert mf.converged,i
 dm=mf.make_rdm1()
 T=X@mf.get_fock(dm=dm)@X
 Dt=Y@dm@Y
 e,u=np.linalg.eigh(B)
 M=u.T@qm.dictionary(A,B,ids,z,r,n)@u
 F,D=qm.predict(e,M,n,np.load('qo2_weights.npz')['qo2'])
 F,D=u@F@u.T,u@D@u.T
 G=X@mf.get_fock(dm=X@D@X)@X
 Db=eng.occ_density(B,n)
 L=X@mf.get_fock(dm=X@Db@X)@X
 def gap(H):return np.diff(np.linalg.eigvalsh(H)[n-1:n+1])[0]*qm.EV
 rows=[]
 for name,H,P in [('B',B,Db),('QO2',F,D),('third',L,eng.occ_density(L,n)),('QO2+1',G,eng.occ_density(G,n))]:
  J=X@mf.get_fock(dm=X@P@X)@X
  rows.append(dict(id=i,method=method,model=name,ref_gap=gap(T),gap=gap(H),gap_ae=abs(gap(H)-gap(T)),density=np.linalg.norm(P-Dt),fock=np.mean(abs(H-T))*qm.EV*1000,comm=np.linalg.norm(J@P-P@J)))
 return rows
if __name__=='__main__':
 data=json.load(open('extra.json'))
 assert set(x[0] for x in data)==set(json.load(open('qo2_manifest.json'))['old8'])
 for method,subset in [('RHF',data),('B3LYP',data[:30])]:
  with Pool(2) as pool:
   d=pd.DataFrame([v for row in pool.imap(run,[(x,method) for x in subset]) for v in row])
  d.to_csv('qo2_results/pilot_'+method+'.csv',index=False)
  print(d.groupby('model')[['gap_ae','density','fock']].mean(),d.groupby('model').comm.median(),flush=True)
