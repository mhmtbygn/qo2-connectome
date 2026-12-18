from qo2_engine import setup,two_builds,EV
import numpy as np, json,time,sys,csv
from qo2_model import dictionary,predict
from pathlib import Path
C=np.load(Path(__file__).with_name('qo2_weights.npz'))['qo2']
def infer(A,B,n,ids,z,r):
 e,u=np.linalg.eigh(B)
 M=u.T@dictionary(A,B,ids,z,r,n)@u
 F,D=predict(e,M,n,C)
 return u@F@u.T,u@D@u.T
def run(z,r,method,basis='sto-3g',xc=None):
 t=time.perf_counter()
 mf,X,Y,n,ids=setup(z,r,basis)
 if xc:
  from pyscf import dft
  mf=dft.RKS(mf.mol);mf.xc=xc;mf.grids.level=1;mf.chkfile=None;mf.conv_tol=1e-9
 count=[];v=mf.get_veff;f=mf.get_fock;ab=[]
 def veff(*args,**kw):
  count.append(1)
  return v(*args,**kw)
 mf.get_veff=veff
 def fock(*a,**kw):
  out=f(*a,**kw)
  if len(a)>4 and a[4] in (0,1):
   ab.append(X@(a[0]+a[2])@X)
   if a[4]==1:
    F,D=infer(*ab,n,ids,z,r)
    return Y@F@Y
  return out
 dm=None;res={}
 if method=='insert':mf.get_fock=fock
 if method in ('restart','check','xyz'):
  A,B=two_builds(mf,X,n);F,D=infer(A,B,n,ids,z,r);dm=X@D@X
  if method=='xyz':return F,D,X,dm
  if method=='check':
   H=mf.get_hcore();start=time.perf_counter();G=X@(H+mf.get_veff(dm=dm))@X
   res=dict(extra_s=time.perf_counter()-start,comm=np.linalg.norm(G@D-D@G),diff=np.linalg.norm(G-F),gap=np.diff(np.linalg.eigvalsh(F)[n-1:n+1])[0]*EV,guess=mf.mol.energy_nuc()+np.sum(D*(G+X@H@X))/2)
   dm=None
 E=mf.kernel(dm0=dm);elapsed=time.perf_counter()-t
 if method=='insert':assert len(ab)==2
 if method=='check':
  T=X@mf.get_fock(dm=mf.make_rdm1())@X
  res.update(gaperr=abs(res['gap']-np.diff(np.linalg.eigvalsh(T)[n-1:n+1])[0]*EV),fock=np.mean(abs(T-F))*EV*1000,energy_mEh=1000*(res['guess']-E),input_gaperr=abs(np.diff(np.linalg.eigvalsh(B)[n-1:n+1])[0]*EV-(np.linalg.eigvalsh(T)[n]-np.linalg.eigvalsh(T)[n-1])*EV))
 return dict(method=method,basis=basis,xc=xc or 'RHF',cycles=mf.cycles,calls=len(count),seconds=elapsed,E=E,ok=mf.converged,**res)
if __name__=='__main__':
 rows=json.load(open('extra.json'))
 with open('pilot.csv','w') as o:
  for j,(i,z,r,_) in enumerate(rows):
   methods=['minao','restart','insert']
   for m in ['check']+methods[j%3:]+methods[:j%3]:
    row=dict(id=i,**run(z,r,m))
    if j==0 and m=='check':w=csv.DictWriter(o,row);w.writeheader()
    w.writerow(row);o.flush()
