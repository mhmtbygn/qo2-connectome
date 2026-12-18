import pandas as pd,numpy as np,json
from pathlib import Path
root=Path('qo2_results')
a=pd.read_csv(root/'test_metrics.csv.gz')
q=json.load(open(root/'q7_overlap.json'))
assert len(a)==103950
v=pd.read_csv(root/'val_agg.csv');assert v.model.str.startswith('g_').sum()==158
s=pd.read_csv(root/'scf_results.csv');assert len(s)==10000
s['estimate']=1+s.cycles+s.extra_builds
s.groupby('guess')[['cycles','estimate','converged']].mean().to_csv('scf_recalculated.csv')
a['absH']=abs(a.homo_err);a['absL']=abs(a.lumo_err)
for name,ids in [('full',q['q7_overlap_full']),('skeleton',q['q7_overlap_skeleton'])]:
 a.loc[(a.set=='q7')&~a.id.isin(ids+q['q7_nokey'])].groupby('model')[['gap_ae','density','matrix']].mean().to_csv(name+'_filtered.csv')
a.groupby(['set','model'])[['gap_ae','density','matrix','max_angle','absH','absL']].mean().to_csv('operator_recalculated.csv')
t=pd.read_csv('transfer.csv');assert len(t)==30 and t.ok.all()
print(t.groupby(['basis','xc'])[['gaperr','input_gaperr','fock','comm']].mean())
x=pd.read_csv('matched.csv').merge(pd.read_csv('controls.csv'))
for m in [x,x[x.unseen]]:print(m.groupby('model')[['gap','density','fock','KRR']].mean())
d=pd.read_csv('pilot.csv');print(d.groupby('method')[['cycles','calls','seconds','ok']].mean());print(d.groupby('method').seconds.median())
print(d[d.method=='check'][['comm','diff','extra_s','fock','gaperr']].median())
print(d.groupby('id').E.apply(lambda a:a.max()-a.min()).max())
assert len(d)==600 and d.ok.all()
