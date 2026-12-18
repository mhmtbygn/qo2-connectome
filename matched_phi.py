"""Compact PhiSNet adaptation, T-B residual in the orthogonal AO frame. Uses a matched 600/150 split."""
import qo2_model as qm
import numpy as np,torch,time,json,pandas as pd
from types import SimpleNamespace
from phi_compact import Phi
from pathlib import Path
torch.set_num_threads(1);torch.manual_seed(42);rng=np.random.default_rng(42)
V=Path('validation')
def datum(row):
 i,z,r,_=row
 with np.load('cache/%s.npz'%i) as f:d=dict(f)
 d.update(id=i,z=z,r=np.array(r),n=int(d['n']))
 return d
def batch(rows,model):return model(rows)
def metric(d,H):
 n=d['n'];e,u=np.linalg.eigh(H)
 assert np.max(abs(H-H.T))<1e-6
 return [abs(H-d['T']).mean()*qm.EV*1000,np.linalg.norm(2*u[:,:n]@u[:,:n].T-d['D']),abs(np.diff(e)[n-1]-np.diff(np.linalg.eigvalsh(d['T']))[n-1])*qm.EV]
if __name__=='__main__':
 train=[datum(x) for x in json.load(open('small.json'))]
 test=[datum(x) for x in json.load(open('extra.json'))]
 print('start',len(train),len(test),flush=True)
 model=Phi()
 print('weights',sum(p.numel() for p in model.parameters()),flush=True)
 opt=torch.optim.Adam(model.parameters(),lr=.003)
 hist=[]
 for epoch in range(12):
  losses=[];t=time.time()
  for j,ind in enumerate(np.array_split(rng.permutation(len(train)),38)):
   rows=[train[h] for h in ind]
   opt.zero_grad()
   pred=batch(rows,model)
   loss=torch.stack([((H-torch.tensor((x['T']-x['B'])*100,dtype=torch.float32))**2).mean() for x,H in zip(rows,pred)]).mean()
   assert torch.isfinite(loss)
   loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),5)
   opt.step();losses.append(loss.item())
   if j==0:print('step',epoch,time.time()-t,loss.item(),flush=True)
  hist.append([epoch,np.mean(losses),time.time()-t])
  print(hist[-1],flush=True)
  pd.DataFrame(hist,columns=['epoch','loss','seconds']).to_csv(V/'phi_history.csv',index=False)
  torch.save(model.state_dict(),V/'phi_compact.pt')
 c=qm.fit([qm.featurize(d)[1] for d in train],ridge=.001,front=.1,lam=1.)
 np.save(V/'matched_weights.npy',c)
 results=[];model.eval()
 with torch.no_grad():
  for chunk in np.array_split(np.arange(len(test)),15):
   rows=[test[i] for i in chunk]
   for d,H in zip(rows,batch(rows,model)):
    f,_=qm.featurize(d)
    F,_=qm.predict(f['e'],f['M'],f['n'],c)
    for name,h in [('B',d['B']),('Phi-compact',d['B']+H.numpy()/100),('QO2-600',f['u']@F@f['u'].T)]:
     results.append([d['id'],name,*metric(d,h)])
 pd.DataFrame(results,columns=['id','model','fock','density','gap_ae']).to_csv(V/'phi_matched.csv',index=False)
