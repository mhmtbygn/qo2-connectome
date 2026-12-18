"""Aggregate paired measurements. Within each experimental family use aligned records."""
import numpy as np,pandas as pd,json
from validation_summary import V,boot
def neural():
 p=pd.read_csv(V/'phi_matched.csv')
 q=pd.read_csv(V/'qh_matched.csv')
 np.testing.assert_allclose(p[p.model!='Phi-compact'].iloc[:,2:].values,q[q.model!='QHNet-small'].iloc[:,2:].values,atol=1e-8)
 z=pd.concat([p,q[q.model=='QHNet-small']])
 z.to_csv(V/'network_all.csv',index=False)
 f={i:''.join(sorted(s)) for i,s,*_ in json.load(open('extra.json'))}
 a=z.pivot(index='id',columns='model',values='gap_ae')
 rows=[]
 for name in ['B','QO2-600','Phi-compact','QHNet-small']:
  d=z[z.model==name];err=a[name]-a['QO2-600']
  assert len(d)==150 and not err.isna().any()
  rows.append([name,len(d),d.gap_ae.mean(),d.density.mean(),d.fock.mean(),err.mean(),*boot(err,err.index.map(f))])
 c=pd.DataFrame(rows,columns=['model','n','gap','density','fock','delta','lo','hi'])
 c.to_csv(V/'network_summary.csv',index=False);print(c)
def solver():
 z=pd.read_csv(V/'solver_held.csv')
 assert len(z)==2304 and z.converged.all() and z.error.abs().max()<1e-7
 labels=['CDIIS','Shift only','Shift + rotation']
 z['method']=np.where(z.blend>0,labels[2],np.where(z['shift']>0,labels[1],labels[0]))
 p=z.groupby(['id','method']).seconds.median().unstack()
 assert len(p)==256 and z.groupby(['id','method']).size().eq(3).all()
 a=pd.read_csv(V/'holdout_predictions.csv');f=a[a.group!='G2'].set_index('id').formula;f.index=f.index.astype(int)
 rng=np.random.default_rng(42)
 rows=[]
 for name in labels:
  ratios=p[name]/p[labels[0]]
  # Formula clusters preserve paired per-molecule medians.
  groups=[g.values for _,g in ratios.groupby(f)]
  sets=rng.integers(len(groups),size=(5000,len(groups)))
  ci=np.percentile([np.median(np.concatenate([groups[h] for h in idx])) for idx in sets],[2.5,97.5])
  s=z[z.method==name]
  rows.append([name,s.builds.mean(),p[name].median()*1000,s.error.abs().max(),ratios.median(),*ci])
 r=pd.DataFrame(rows,columns=['method','builds','ms','max_error','ratio','lo','hi'])
 r.to_csv(V/'solver_summary.csv',index=False);print(r)
def refs():
 rows=[]
 for tag in ['sto','def']:
  a=pd.read_csv(V/f'replay_{tag}.csv')
  p=pd.read_csv(V/f'pred_{tag}.csv')
  s=a.difference.abs()
  assert len(a)==(7071 if tag=='sto' else 800)
  rows.append([tag,len(a),s.count(),s.median(),s.max(),p.gap_mae.mean(),p.density.mean(),p.fock.mean()])
 t=pd.DataFrame(rows,columns=['family','n','pairs','median_abs','max_abs','gap','density','matrix'])
 t.to_csv(V/'reference_summary.csv',index=False);print(t)
if __name__=='__main__':neural();solver();refs()
