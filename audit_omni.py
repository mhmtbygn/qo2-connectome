import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
p=Path('omni_results'); r=pd.read_csv(p/'predictions.csv'); rows=sum([json.load(open(x+'.json')) for x in ['large','extra']],[]); groups={x[0]:''.join(sorted(x[1])) for x in rows}; rng=np.random.default_rng(83); out=[]
for size,s in r.groupby('size'):
    base=s[s.model=='legacy78'].set_index('id');
    for model in ['omni44','omni44_matrix']:
        a=s[s.model==model].set_index('id').loc[base.index];
        for metric,x in [('gap',abs(a.gap-a.ref_gap)-abs(base.gap-base.ref_gap)),('density',a.density-base.density),('matrix',a.matrix-base.matrix)]:
            x=x.rename('delta').to_frame();x['group']=x.index.map(groups); g=x.groupby('group').delta.agg(['sum','count','mean']); idx=rng.integers(len(g),size=(5000,len(g))); boot=g['sum'].to_numpy()[idx].sum(1)/g['count'].to_numpy()[idx].sum(1); lo,hi=np.quantile(boot,[.025,.975]); out.append(dict(size=int(size),model=model,metric=metric,groups=len(g),delta=x.delta.mean(),lo=lo,hi=hi,p=wilcoxon(g['mean']).pvalue))
s=pd.DataFrame(out); order=np.argsort(s.p); adj=np.empty(len(s)); adj[order]=np.minimum(1,np.maximum.accumulate(s.p.to_numpy()[order]*(len(s)-np.arange(len(s)))));s['holm']=adj;s.to_csv(p/'paired.csv',index=False)
for (size,model),a in r.groupby(['size','model']):
    print(size,model,'R2',1-np.sum((a.gap-a.ref_gap)**2)/np.sum((a.ref_gap-a.ref_gap.mean())**2))
print(s.to_string(index=False))
