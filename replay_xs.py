"""Recheck molecule identity, basis, convergence and gap. Refit frozen settings and compute test errors."""
import qo2_model as qm
import pandas as pd, numpy as np,json,sys
from pathlib import Path
V=Path('validation');R=Path('qo2_results');cache=Path('../cache')
def replay(which):
 small=which=='sto'
 old=pd.read_csv(R/'dataset_stats.csv').set_index(['set','id']) if small else pd.read_csv(R/'basis/test_rhf_def2-svp.csv').query("model=='qo2'").set_index('id')
 plan=json.load(open('qo2_manifest.json' if small else R/'basis/basis_plan.json'))
 rows=[];S=[];tst=[]
 main=np.load('qo2_weights.npz' if small else R/'basis/weights_rhf_def2-svp.npz')['qo2']
 for tag in (['dev','old8','t8','t9','q7'] if small else ['train','test8','test9']):
  for i in plan[tag]:
   name=f"{'q7' if tag=='q7' else 'qm9'}_{i}" if small else f'{tag}_{i}'
   path=(cache/'refs' if small else cache/'basis/rhf_def2-svp')/(name+'.npz')
   d=qm.load_ref(path);n=d['n']
   assert d['ok'] and np.isfinite(d['T']).all()
   gap=np.diff(np.linalg.eigvalsh(qm.sym(d['T'])))[n-1]*qm.EV
   orig=old.loc[(tag,i),'ref_gap'] if small else (old.loc[name,'ref_gap'] if tag!='train' else np.nan)
   rows.append([tag,i,len(d['A']),n,d['E'],gap,orig,gap-orig,int(d['k'])])
   f,st=qm.featurize(d)
   if tag in ('train','dev'):S.append(st)
   else:
    F,D=qm.predict(f['e'],f['M'],n,c)
    m=qm.metrics(f,F,D)
    tst.append([tag,i,abs(m['gap']-m['ref_gap']),m['density'],m['matrix']])
  if tag in ('dev','train'):
   c=qm.StatSum(S).fit(ridge=.001,front=.1,lam=1)
   np.save(V/f'weights_{which}.npy',c)
  print(tag,len(rows),flush=True)
 a=pd.DataFrame(rows,columns=['set','id','nao','n','energy','gap','archive_gap','difference','cycles'])
 a.to_csv(V/f'replay_{which}.csv',index=False)
 t=pd.DataFrame(tst,columns=['set','id','gap_mae','density','fock'])
 t.to_csv(V/f'pred_{which}.csv',index=False)
 print(a.difference.abs().describe(),np.max(abs(c-main)),t.groupby('set').mean(),flush=True)
if __name__=='__main__':replay(sys.argv[1])
