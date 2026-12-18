"""Formula bootstrap for frozen gap models and paired B3LYP updates."""
import numpy as np,pandas as pd,json
from pathlib import Path
V=Path('validation')
def boot(delta,groups,seed=20261218):
 g=pd.DataFrame(dict(y=np.array(delta),key=np.array(groups))).groupby('key').y.agg(['sum','count'])
 W=np.random.default_rng(seed).multinomial(len(g),np.repeat(1/len(g),len(g)),5000)
 return np.percentile((W@g['sum'].values)/(W@g['count'].values),[2.5,97.5])
if __name__=='__main__':
 a=pd.read_csv(V/'holdout_predictions.csv')
 gs=[('QM9-8',a[a.group=='new8']),('QM9-9',a[a.group=='new9']),('G2',a[a.group=='G2']),('G2 novel',a[(a.group=='G2')&a.new_formula])]
 rows=[]
 for name,g in gs:
  e=g[['b_gap','gap_pred','shift','ridge','poly2','rbf','mlp']].sub(g.gap_ref,axis=0).abs()
  for model in e.columns:
   delta=e[model]-e['shift']
   rows.append([name,len(g),g.formula.nunique(),model,e[model].mean(),delta.mean(),*boot(delta,g.formula)])
 z=pd.DataFrame(rows,columns=['set','n','formulas','model','mae','delta','lo','hi']);print(z[z.model.isin(['rbf','mlp'])].round(4))
 z.to_csv(V/'holdout_stats.csv',index=False)
 data=pd.read_csv(V/'dft_150.csv')
 f={i:''.join(sorted(z)) for i,z,*_ in json.load(open('extra.json'))}
 rows=[]
 for measure in ['gap_ae','density','fock','comm']:
  p=data.pivot(index='id',columns='model',values=measure)
  for left,right in [('QO2','B'),('QO2+1','third')]:
   delta=p[left]-p[right]
   rows.append([measure,left,right,delta.mean(),*boot(delta,p.index.map(f))])
 z=pd.DataFrame(rows,columns=['metric','first','second','delta','lo','hi']);print(z.round(4))
 z.to_csv(V/'dft_intervals.csv',index=False)
