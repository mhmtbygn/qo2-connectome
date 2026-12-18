from qo2_engine import EV
import numpy as np,json,pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem import rdDetermineBonds
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
RDLogger.DisableLog('rdApp.*')
def data(name):
 rows=[]
 for i,z,r,_ in json.load(open(name+'.json')):
  with np.load(f'cache/{i}.npz') as f:
   n=int(f['n']);A,B,T=[f[k] for k in 'ABT']
  def frontier(a):return np.linalg.eigvalsh(a)[n-1:n+1]*EV
  x=[z.count(k) for k in 'HCNOF']+list(frontier(A))+list(frontier(B))+[np.linalg.norm(B-A)]
  mol=Chem.MolFromXYZBlock(str(len(z))+'\n\n'+'\n'.join(k+' '+' '.join(map(str,a)) for k,a in zip(z,r))+'\n')
  try:
   rdDetermineBonds.DetermineBonds(mol,charge=0);mol=Chem.RemoveHs(mol)
   scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or 'acyclic'
  except Exception:scaffold='unresolved'
  rows.append([i,scaffold,np.diff(frontier(T))[0],*x])
 return pd.DataFrame(rows)
train=data('small');test=data('extra')
k=make_pipeline(StandardScaler(),KernelRidge(alpha=.01,kernel='rbf',gamma=.1))
k.fit(train.iloc[:,3:],train[2]-train[11]+train[10])
out=pd.DataFrame(dict(id=test[0],scaffold=test[1],unseen=~test[1].isin(set(train[1])|{'acyclic','unresolved'}),KRR=abs(k.predict(test.iloc[:,3:])+test[11]-test[10]-test[2])))
out.to_csv('controls.csv',index=False);print(out.unseen.sum(),out.KRR.mean(),(train[1]=='unresolved').sum(),(test[1]=='unresolved').sum())
