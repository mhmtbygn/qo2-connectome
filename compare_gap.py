"""Post hoc gap benchmarks from archived predictions. Run from package root."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd, sklearn
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from pathlib import Path
R=Path('qo2_results')
o=pd.read_csv(R/'calibration/oof_dev.csv').assign(set='dev')
m=pd.read_csv(R/'test_metrics.csv.gz')
m=m[m.set!='old8']
c=pd.read_csv(R/'calibration/test_calibrated.csv.gz')
k=['set','id']
t=m[m.model=='qo2'][k+['gap','ref_gap']].rename(columns={'gap':'gap_pred','ref_gap':'gap_ref'}).merge(c[c.model=='qo2'][k+['formula']],on=k,validate='1:1')
d=pd.concat([o,t]).merge(pd.read_csv(R/'dataset_stats.csv'),on=k,validate='1:1')
assert len(d)==6921 and np.allclose(d.ref_gap,d.gap_ref)
a=d.set=='dev'
X=np.column_stack([d.formula.str.extract(e+r'(\d+)')[0].fillna(0).astype(float) for e in 'CNOFH']+[d.b_gap])
Y=d.gap_ref.values
pred=t[k+['formula','gap_ref']].copy()
assert pred[k].equals(d.loc[~a,k].reset_index(drop=True))
for col in ['two_build','legacy78','omni44','qo2d','qo2']:
 pred=pred.merge(m[m.model==col][k+['gap']].rename(columns={'gap':col}),on=k,validate='1:1')
for col in ['qo2_shift','qo2_affine']:
 pred=pred.merge(c[c.model==col][k+['gap_err']].rename(columns={'gap_err':col}),on=k,validate='1:1')
 pred[col]+=pred.gap_ref
for mode in ['direct','residual']:
 x=X if mode=='direct' else np.column_stack([X,d.gap_pred])
 base=np.zeros(len(d)) if mode=='direct' else d.gap_pred.values
 for name,model in [('ridge',Ridge(alpha=1)),('poly2',make_pipeline(PolynomialFeatures(2,include_bias=False),Ridge(alpha=1))),('rbf',KernelRidge(alpha=.1,kernel='rbf',gamma=1/x.shape[1])),('mlp',MLPRegressor(hidden_layer_sizes=(64,32),random_state=42,max_iter=1500))]:
  f=make_pipeline(StandardScaler(),model).fit(x[a],(Y-base)[a])
  pred[mode+'_'+name]=base[~a]+f.predict(x[~a])
assert len(pred)==3000
pred.to_csv(R/'gap_predictions.csv.gz',index=False)
rows=[]
rng=np.random.default_rng(42)
for tag,g in pred.groupby('set'):
 assert len(g)==1000
 e=g.iloc[:,4:].sub(g.gap_ref,axis=0).abs()
 z=e.sub(e.qo2_shift,axis=0).groupby(g.formula).sum()
 n=g.groupby('formula').size()
 W=rng.multinomial(len(n),np.ones(len(n))/len(n),5000)
 l,h=np.percentile((W@z.values)/(W@n.values)[:,None],[2.5,97.5],axis=0)
 rows.append(pd.DataFrame(dict(dataset=tag,mae=e.mean(),rmse=np.sqrt((e**2).mean()),delta=e.mean()-e.qo2_shift.mean(),low=l,high=h)))
r=pd.concat(rows)
r.to_csv(R/'gap_comparison.csv')
print(sklearn.__version__,r.round(4))
