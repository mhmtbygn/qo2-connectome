"""Out-of-sample evaluation. Run after qo2_prepare.py. No model choice on these records."""
import qo2_engine as qe,qo2_model as qm
from pathlib import Path
from multiprocessing import Pool
import numpy as np,json,pandas as pd,pickle
from ase.collections import g2
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
V=Path('validation')
W=np.load('qo2_weights.npz')['qo2']
def samples():
 man=json.load(open('qo2_manifest.json'))
 used=set(sum([man[x] for x in ('dev','old8','t8','t9')],[]))
 rows=pickle.load(open('../cache/qm9_rows.pkl','rb'))
 rng=np.random.default_rng(20261217); out=[]
 for size in (8,9):
  pool=[(i,z,r) for i,z,r,_ in rows if i not in used and len(z)-z.count('H')==size]
  for j in rng.permutation(len(pool))[:128]:
   i,z,r=pool[j]
   out.append(('new'+str(size),str(i),z,r.tolist()))
 for name in g2.names:
  a=g2[name];z=''.join(a.get_chemical_symbols())
  if len(a)>1 and set(a.get_chemical_symbols())<=set('HCNOF') and sum(abs(a.get_initial_magnetic_moments()))==0:
   out.append(('G2',name,z,a.positions.tolist()))
 return out
def one(job):
 group,i,z,r=job
 mf,X,Y,n,ids=qe.setup(z,r)
 A,B=qe.two_builds(mf,X,n)
 e,u=np.linalg.eigh(qm.sym(B)); M=u.T@qm.dictionary(A,B,ids,z,r,n)@u
 F,D=qm.predict(e,M,n,W)
 gap=lambda H:np.diff(np.linalg.eigvalsh(qm.sym(H))[n-1:n+1])[0]*qm.EV
 ef=mf.kernel()
 if not mf.converged:raise RuntimeError(i)
 dm=mf.make_rdm1();T=X@mf.get_fock(dm=dm)@X
 f=''.join(f'{k}{z.count(k)}' for k in 'CNOFH' if z.count(k))
 return dict(group=group,id=i,formula=f,gap_ref=gap(T),b_gap=gap(B),gap_pred=gap(F),density=np.linalg.norm(u@D@u.T-Y@dm@Y),fock=abs(u@F@u.T-T).mean()*1000*qm.EV,energy=ef)
def features(t):return np.column_stack([t.formula.str.extract(e+r'(\d+)')[0].fillna(0).astype(float) for e in 'CNOFH']+[t.b_gap,t.gap_pred])
def apply(t):
 a=pd.read_csv('qo2_results/calibration/oof_dev.csv')
 b=pd.read_csv('qo2_results/dataset_stats.csv')
 a=a.merge(b[b.set=='dev'][['id','b_gap']],on='id',validate='1:1')
 assert len(a)==3921
 t['new_formula']=~t.formula.isin(a.formula)
 t['shift']=t.gap_pred-json.load(open('qo2_results/calibration/calibration.json'))['shift']
 for name,m in [('ridge',Ridge(alpha=1)),('poly2',make_pipeline(PolynomialFeatures(2,include_bias=False),Ridge(alpha=1))),('rbf',KernelRidge(alpha=.1,kernel='rbf',gamma=1/7)),('mlp',MLPRegressor(hidden_layer_sizes=(64,32),random_state=42,max_iter=1500))]:
  model=make_pipeline(StandardScaler(),m).fit(features(a),a.gap_ref-a.gap_pred)
  t[name]=t.gap_pred+model.predict(features(t))
 return t
if __name__=='__main__':
 jobs=samples();json.dump(jobs,open(V/'holdout_plan.json','w'))
 with Pool(2) as pool:
  with open(V/'holdout_raw.csv','w') as f:
   for k,row in enumerate(pool.imap(one,jobs[::-1])):
    pd.DataFrame([row]).to_csv(f,index=False,header=k==0);f.flush()
 t=apply(pd.read_csv(V/'holdout_raw.csv'))
 t.to_csv(V/'holdout_predictions.csv',index=False)
