"""Matched errors and leave-one-formula-out sensitivity for the JCTC supporting file."""
import numpy as np,pandas as pd,json
from validation_summary import V,boot
f={i:''.join(sorted(s)) for i,s,*_ in json.load(open('extra.json'))}
out=[]
def calc(name,key,delta,g):
 a=pd.DataFrame({'d':np.asarray(delta),'g':list(g)})
 assert not a.isna().any().any()
 t=a.groupby('g').d.agg(['sum','count','mean'])
 j=(a.d.sum()-t['sum'])/(len(a)-t['count'])
 out.append([name,key,len(a),len(t),a.d.mean(),*boot(a.d,a.g),t['mean'].mean(),j.min(),j.max(),(a.d<0).sum()])
a=pd.read_csv(V/'network_all.csv')
for key in ['fock','density','gap_ae']:
 b=a.pivot(index='id',columns='model',values=key)
 for m in ['Phi-compact','QHNet-small']:calc(m,key,b[m]-b['QO2-600'],b.index.map(f))
s=pd.read_csv(V/'holdout_predictions.csv')
for name,g in list(s.groupby('group'))+[('G2 novel',s[(s.group=='G2')&s.new_formula])]:
 calc(name,'gap_ae',(g.rbf-g.gap_ref).abs()-(g['shift']-g.gap_ref).abs(),g.formula)
r=pd.DataFrame(out,columns='sample metric n formulas delta lo hi balanced min_drop max_drop wins'.split())
r.to_csv(V/'sensitivity.csv',index=False)
print(r.round(4).to_string(index=False))
