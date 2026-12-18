"""Development screen and held-out paired timing. Same stopping rules, common warm ERIs."""
import qo2_engine as qe,qo2_model as qm,qo2_physics as ph
import numpy as np,pandas as pd,time,json,sys
from pathlib import Path
V=Path('validation')
clock=time.perf_counter
def coeffs():
 stats=[]
 for i,z,r,_ in json.load(open('small.json')):
  with np.load(f'cache/{i}.npz') as f:d=dict(f)
  d.update(z=z,r=np.asarray(r),n=int(d['n']))
  stats.append(qm.featurize(d)[1])
 # retain local/element channels, VJ, J², V*local, U², weighted updates and distance
 keep=list(range(16))+list(range(17,22))+[41,42]
 c=qm.fit(stats,terms=keep,ridge=.001,front=.1,lam=1)
 np.save(V/'generator.npy',c[2])
def compact(A,B,z,r,ids,c):
 U=B-A;local=ids[:,None]==ids;V=B*~local;J=U*~local
 el=np.array(['HCNOF'.index(k) for k in z])[ids]
 a=c[2:12:2][el];b=c[3:12:2][el]
 w=np.sqrt(np.bincount(ids,weights=(V**2).sum(axis=1)))[ids]
 h=np.exp(-((r[:,None]-r[None,:])**2).sum(2)/4)[ids[:,None],ids]
 W=np.where(local,c[0]+a+c[20]*(w[:,None]+w),c[1]+b[:,None]+b+c[21]*(w[:,None]+w))
 M=U*(W+c[42]+(c[41]-c[42])*h)
 X=V@(c[13]*J+c[17]*U*local)
 M+=qm.sym(X)+(c[12]-c[13])*qm.sym(V@J)*local
 M+=(J@J)*np.where(local,c[14],c[15])+(U@U)*np.where(local,c[18],c[19])
 return M
def rotate(A,B,n,z,r,ids,c,full=False):
 u=np.linalg.eigh(qm.sym(B))[1];o=u[:,:n];v=u[:,n:]
 M=np.einsum('i,ijk->jk',c,qm.dictionary(A,B,ids,z,r,n)) if full else compact(A,B,z,r,ids,c)
 y,t,vt=np.linalg.svd(v.T@M@o,full_matrices=False)
 # rectangle-safe principal plane rotation
 U=o+((o@vt.T)*(np.cos(t)-1)+(v@y)*np.sin(t))@vt
 return 2*U@U.T
def solve(build,D0,n,z,r,ids,c,blend,shift):
 t=clock();start=build.calls;D=D0;di=ph.DIIS();prev=None
 for j in range(100):
  H,E=build(D)
  if j>0:
   g=2*np.linalg.norm(u[:,n:].T@H@u[:,:n])
   if abs(E-prev)<1.e-9 and g<np.sqrt(1e-9):return build.calls-start,E,clock()-t,True
  else:A=H
  di.push(H,H@D-D@H)
  F=di.extrapolate()
  if j>=2 and shift:F=F+shift*.5*D
  D,_,u=ph.aufbau(F,n)
  if j==1 and blend:
   D=(1-blend)*D+blend*rotate(A,H,n,z,r,ids,c)
  prev=E
 return build.calls-start,E,clock()-t,False
def bench(job):
 i,z,r,Eref,arms,reps=job
 r=np.array(r);c=np.load(V/'generator.npy')
 mf,X,Y,n,ids=qe.setup(z,r);build=ph.Builder(mf,X,Y)
 D0=Y@mf.get_init_guess(key='minao')@Y
 build(D0)
 rows=[]
 for rep in range(reps):
  for h in np.random.default_rng(int(i)+rep).permutation(len(arms)):
   blend,shift=arms[h]
   k,e,t,ok=solve(build,D0,n,z,r,ids,c,blend,shift)
   rows.append([i,rep,blend,shift,k,e-Eref,t,ok])
 return rows
def run(mode):
 if mode=='screen':
  coeffs()
  rows=[(i,z,r,float(np.load(f'cache/{i}.npz')['E'])) for i,z,r,_ in json.load(open('large.json'))]
  arms=[(b,s) for b in (0,.5,1) for s in (0,.05,.1,.15,.2)]
  reps=1
 else:
  hp=json.load(open(V/'solver_choice.json'))
  arms=hp['arms'];reps=hp['reps']
  a=pd.read_csv(V/'holdout_predictions.csv').set_index('id')
  rows=[(int(i),z,r,a.loc[str(i),'energy']) for g,i,z,r in json.load(open(V/'holdout_plan.json')) if g.startswith('new')]
 with open(V/f'solver_{mode}.csv','w') as out:
  for j,row in enumerate(rows):
   pd.DataFrame(bench((*row,arms,reps)),columns=['id','rep','blend','shift','builds','error','seconds','converged']).to_csv(out,index=False,header=j==0);out.flush()
if __name__=='__main__':run(sys.argv[1])
