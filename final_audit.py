"""Cache-only audit. Historical controls are not independent new tests."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,numpy as np,pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from qo2_model import featurize,predict,fit,metrics,fixed_gap,gap_attribution,generator_terms,density_xai,charge_attribution,EV
from qo2_pipeline import formula,cluster_boot
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT);OUT=ROOT/'final_results';OUT.mkdir(exist_ok=True)
def read(name):
 for i,z,r,_ in json.load(open(name+'.json')):
  with np.load(f'cache/{i}.npz') as a:d={k:a[k] for k in a.files}
  d.update(z=z,r=np.array(r),n=int(d['n']));assert bool(d['ok'])
  f,s=featurize(d);yield i,d,f,s

def shift_gap(F,D,delta):
 n=int(round(np.trace(D)/2));e=np.linalg.eigvalsh(F);g=e[n]-e[n-1]
 return F+max(delta/EV,1e-7-g)/2*(np.eye(len(F))-D)

def main():
 train=list(read('small'));groups=np.array([formula(d['z']) for _,d,_,_ in train]);stats=[s for _,_,_,s in train]
 def model(ix):return fit([stats[j] for j in ix],ridge=.001,front=.1,lam=1)
 oof=np.empty(len(train));folds=[]
 for k,(tr,va) in enumerate(GroupKFold(5).split(np.arange(len(train)),groups=groups)):
  c=model(tr)
  for j in va:
   f=train[j][2];F,D=predict(f['e'],f['M'],f['n'],c);m=metrics(f,F,D);oof[j]=m['gap']-m['ref_gap'];folds.append(dict(id=train[j][0],formula=groups[j],fold=k,signed_error=oof[j]))
 pd.DataFrame(folds).to_csv(OUT/'formula_oof.csv',index=False)
 delta=-float(np.median(oof));c=model(range(len(train)));frozen=np.load('qo2_weights.npz')['qo2']
 np.savez_compressed(OUT/'calibration.npz',coeff=c,delta_eV=delta)
 rows=[];xai=[];ranks=[]
 for subset,source in [('historical-100',read('large')),('Legacy-8',read('extra')),('fit-600',iter(train))]:
  for i,d,f,s in source:
   e,M,n,u=f['e'],f['M'],f['n'],f['u'];F,D,K,H,shift=predict(e,M,n,frozen,True)
   a,gs,before=fixed_gap(e,M,n,frozen);b,gshift,after=gap_attribution(e,M,n,frozen)
   ph=density_xai(K,generator_terms(frozen,M,n),n);q=charge_attribution(ph,u,d['ids']);D0=np.diag(np.r_[np.full(n,2.),np.zeros(len(e)-n)])
   xai.append(dict(subset=subset,id=i,gap_before=abs(before),gap_after=abs(after),term_change_l1=np.sum(abs(a-b)),density_closure=np.linalg.norm(ph.sum(0)-(D-D0)),charge_closure=np.max(abs(q.sum(1))),sector_shift=gshift))
   if subset=='fit-600':continue
   for label,ff,dd in [('frozen',F,D),('matched',*predict(e,M,n,c))]:
    variants=[(label,ff)]
    if label=='matched':variants.append(('matched_calibrated',shift_gap(ff,dd,delta)))
    for mod,fx in variants:
     m=metrics(f,fx,dd);rows.append(dict(subset=subset,id=i,formula=formula(d['z']),model=mod,gap_ae=abs(m['gap']-m['ref_gap']),signed_gap=m['gap']-m['ref_gap'],fock=m['matrix'],density=m['density'],comm=np.linalg.norm(fx@dd-dd@fx)))
 for label in ('raw','occ','vir','gen'):
  R=None
  for _,_,f,_ in train:
   M,n=f['M'],f['n'];block={'raw':M,'occ':M[:,:n,:n],'vir':M[:,n:,n:],'gen':M[:,n:,:n]}[label];X=block.reshape(44,-1).T;R=np.linalg.qr(X if R is None else np.vstack([R,X]),mode='r')
  sv=np.linalg.svd(R,compute_uv=False);rank=int(sum(sv>sv[0]*1e-7));ranks.append(dict(block=label,rank=rank,condition=sv[0]/sv[rank-1]));np.savetxt(OUT/f'svd_{label}.csv',sv,delimiter=',',header='singular_value',comments='')
 x=pd.DataFrame(xai);x.to_csv(OUT/'xai_cache.csv',index=False);r=pd.DataFrame(rows);r.to_csv(OUT/'calibration_predictions.csv',index=False);pd.DataFrame(ranks).to_csv(OUT/'rank.csv',index=False)
 summary=x.groupby('subset').agg(n=('id','size'),before_fail=('gap_before',lambda x:sum(x>=1e-6)),after_fail=('gap_after',lambda x:sum(x>=1e-6)),max_gap=('gap_after','max'),max_density=('density_closure','max'),max_charge=('charge_closure','max'));summary.to_csv(OUT/'xai_summary.csv');print(summary.to_string());print('delta',delta);print(r.groupby(['subset','model'])[['gap_ae','signed_gap','fock','density']].mean().to_string());print(ranks)
 paired=[]
 for sub,g in r.groupby('subset'):
  a=g[g.model=='matched'].set_index('id');b=g[g.model=='matched_calibrated'].set_index('id').loc[a.index];ci,p,k=cluster_boot(b.gap_ae-a.gap_ae,a.formula,np.random.default_rng(83));paired.append(dict(subset=sub,lo=ci[0],hi=ci[1],p=p,formulas=k))
 pd.DataFrame(paired).to_csv(OUT/'calibration_paired.csv',index=False)
 json.dump({'delta_eV':delta,'oof_mae':float(np.mean(abs(oof))),'oof_mean_bias':float(np.mean(oof))},open(OUT/'calibration_summary.json','w'),indent=2)
if __name__=='__main__':main()
