import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from omni import *
OUT=Path('omni_results'); OUT.mkdir(exist_ok=True)
def metrics(d,F,D):
    e,_=state(F,d['n']); t=np.linalg.eigvalsh(d['T']); n=d['n']
    return dict(gap=(e[n]-e[n-1])*EV,ref_gap=(t[n]-t[n-1])*EV,density=np.linalg.norm(D-d['D']),matrix=np.mean(abs(d['u']@(F-d['T'])@d['u'].T))*EV*1000)
def evaluate(d,c):
    F,D,K,H,shift=predict(d['e'],d['M'],d['n'],c,True); m=metrics(d,F,D); m.update(shift=shift,trace=abs(np.trace(D)-2*d['n']),idem=np.linalg.norm(D@D-2*D),projector=np.linalg.norm(F@D-D@F)); return m

def main():
    small,large,extra=[json.load(open(x+'.json')) for x in ('small','large','extra')]
    data=[prepare(x) for x in small+large+extra]; dev=data[:len(small)]; groups=[''.join(sorted(d['row'][1])) for d in dev]
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=123).split(dev,groups=groups)); train=[dev[i] for i in tr]; val=[dev[i] for i in va]
    grid=[]
    for p in (26,44):
      for ridge in (1e-5,1e-3,1e-2):
       for front in (0,.03,.3):
        c=fit(train,p,ridge,front); m=pd.DataFrame([evaluate(d,c) for d in val]); gap=np.mean(abs(m.gap-m.ref_gap)); density=m.density.mean(); grid.append(dict(p=p,ridge=ridge,front=front,gap=gap,density=density,matrix=m.matrix.mean(),score=gap+3*density))
    g=pd.DataFrame(grid).sort_values('score'); g.to_csv(OUT/'validation.csv',index=False); print(g.head(),flush=True)
    configs={'dual26':g[g.p==26].iloc[0],'omni44':g[g.p==44].iloc[0], 'omni44_matrix':g[g.p==44].sort_values('matrix').iloc[0]}; models={key:fit(dev,int(v.p),v.ridge,v.front) for key,v in configs.items()}; np.savez(OUT/'weights.npz',**models)
    old=np.load('results/sector.npy').reshape(3,26); rows=[]; cert=[]
    for j,d in enumerate(data[len(small):]):
        n=d['n']; e=d['e']; M=d['M']; p=26; H=np.diag(e); H[:n,:n]+=np.einsum('i,ijk->jk',old[0],M[:p,:n,:n]); H[n:,n:]+=np.einsum('i,ijk->jk',old[1],M[:p,n:,n:]); H[n:,:n]+=np.einsum('i,ijk->jk',old[2],M[:p,n:,:n]); H[:n,n:]=H[n:,:n].T
        for name,F in [('two_build',np.diag(e)),('legacy78',H)]:
            _,P=state(F,n); rows.append(dict(id=d['row'][0],size=7 if j<len(large) else 8,model=name,**metrics(d,F,2*P)))
        for name,c in models.items(): rows.append(dict(id=d['row'][0],size=7 if j<len(large) else 8,model=name,**evaluate(d,c)))
        F,D,K,H,shift=predict(e,M,n,models['omni44'],True); F=d['u']@F@d['u'].T
        z=complex((e[n]+e[n-1])/2,2.0); G,b,k,ok=resolvent_walk(F,d['ids'],z); err=np.linalg.norm(np.linalg.inv(z*np.eye(len(F))-F)-G,2); cert.append(dict(id=d['row'][0],size=7 if j<len(large) else 8,bound=b,error=err,order=k,accepted=ok))
    r=pd.DataFrame(rows); r.to_csv(OUT/'predictions.csv',index=False); pd.DataFrame(cert).to_csv(OUT/'certificates.csv',index=False)
    r['abs_gap']=abs(r.gap-r.ref_gap); r['sq_gap']=(r.gap-r.ref_gap)**2
    s=r.groupby(['size','model']).agg(n=('id','size'),gap_mae=('abs_gap','mean'),gap_mse=('sq_gap','mean'),density=('density','mean'),matrix=('matrix','mean'),max_trace=('trace','max'),max_idem=('idem','max'),max_comm=('projector','max'),n_shift=('shift',lambda x:(x>0).sum())).reset_index(); s['gap_rmse']=np.sqrt(s.pop('gap_mse')); s.to_csv(OUT/'summary.csv',index=False); print(s.to_string(index=False),flush=True)
    d=data[len(small)+len(large)]; c=models['omni44']; n=d['n']; F,D,K,H,shift=predict(d['e'],d['M'],n,c,True); terms=np.zeros((c.shape[1],len(F),len(F))); terms[:,n:,:n]=c[2,:,None,None]*d['M'][:c.shape[1],n:,:n]; terms[:,:n,n:]=-terms[:,n:,:n].transpose(0,2,1); phi=density_xai(K,terms,n); D0=np.diag(np.r_[np.full(n,2.),np.zeros(len(F)-n)]); closure=np.linalg.norm(phi.sum(0)-(D-D0)); np.savez(OUT/'density_xai.npz',contributions=phi,baseline=D0,predicted=D,orbital_transform=d['u']);
    info=dict(train=len(train),validation=len(val),train_groups=len(set(groups[i] for i in tr)),validation_groups=len(set(groups[i] for i in va)),dev=len(dev),dev_groups=len(set(groups)),selected={key:{k:float(v[k]) for k in ['p','ridge','front','score']} for key,v in configs.items()},xai_id=d['row'][0],xai_closure=closure,cert_accepted=sum(x['accepted'] for x in cert),cert_violations=sum(x['error']>x['bound']+1e-10 for x in cert)); (OUT/'run_info.json').write_text(json.dumps(info,indent=2,default=lambda x:x.item())); print(info,flush=True)
if __name__=='__main__': main()
