"""Recalculate archived primary errors and paired solver uncertainty, without rerunning RHF."""
from pathlib import Path
import numpy as np,pandas as pd,json
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'final_results';OUT.mkdir(exist_ok=True)
a=pd.read_csv(ROOT/'qo2_results/test_metrics.csv.gz');p=a[a.model=='qo2'].copy();assert len(p)==3150 and not p.duplicated(['set','id']).any()
p['signed_gap']=p.gap-p.ref_gap
p.groupby('set').agg(n=('id','size'),gap_mae=('gap_ae','mean'),bias=('signed_gap','mean'),fock=('matrix','mean'),density=('density','mean')).to_csv(OUT/'primary_recalculated.csv')
s=pd.read_csv(ROOT/'qo2_results/scf_results.csv');s['estimate']=s.cycles+1+s.extra_builds
s['determinant_energy_mEh']=np.where(s.guess.isin(['minao','atom','vsap']),np.nan,s.E_guess_err*1000)
s.groupby(['set','guess']).agg(n=('id','size'),convergence=('converged','mean'),cycles=('cycles','mean'),builds=('estimate','mean'),guess_energy_mEh=('determinant_energy_mEh','median')).to_csv(OUT/'scf_by_set.csv')
p=pd.read_csv(ROOT/'pilot.csv');assert len(p)==600 and p.ok.all();v=p[p.method!='check'].pivot(index='id',columns='method',values=['calls','seconds']);rng=np.random.default_rng(83);ix=rng.integers(len(v),size=(5000,len(v)));rows=[]
for model in ['restart','insert']:
 for metric in ['calls','seconds']:
  d=(v[metric][model]-v[metric]['minao']).to_numpy();lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975]);rows.append(dict(model=model,metric=metric,mean_difference=d.mean(),ci_lo=lo,ci_hi=hi,median_difference=np.median(d),n=len(d)))
pd.DataFrame(rows).to_csv(OUT/'solver_paired_ci.csv',index=False)
p[p.method=='check'][['comm','diff','extra_s']].describe(percentiles=[.05,.5,.95]).to_csv(OUT/'physical_residual_distribution.csv')
print(pd.DataFrame(rows).to_string(index=False))
