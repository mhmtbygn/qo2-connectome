from qo2_model import *
import json,pandas as pd
from pathlib import Path
from qo2_engine import occ_density
def read(name):
 for i,z,r,_ in json.load(open(name+'.json')):
  d=dict(np.load(f'cache/{i}.npz'));d.update(z=z,r=np.array(r),n=int(d['n']))
  yield i,d
stats=[];grams=[];num=den=0
def context(f):
 e,n=f['e'],f['n']
 return (e[n]-e[n-1]-.4)/.2
for i,d in read('small'):
 f,s=featurize(d);U=d['B']-d['A']
 num+=np.mean(U*(d['T']-d['B']));den+=np.mean(U*U)
 X=f['M'].reshape(44,-1);grams.append(X@X.T)
 n=d['n'];e=f['e'];x=f['M'][:,n:,:n].reshape(44,-1);w=(e[n:,None]-e[:n]).ravel()
 s.update(energyG=(x*w)@x.T/w.size,energyb=(x*w)@f['K'][n:,:n].ravel()/w.size,ctx=context(f))
 stats.append(s)
alpha=num/den
G=sum(grams);sv=np.sqrt(np.maximum(np.linalg.eigvalsh(G),0))[::-1]
np.savetxt('spectrum.txt',sv)
print('alpha',alpha,'rank',sum(sv>sv[0]*1e-7),'cond',sv[0]/min(sv[sv>sv[0]*1e-7]),sv[-9:])
def refit(st):return fit(st,ridge=.001,front=.1,lam=1)
c=refit(stats);rng=np.random.default_rng(83)
boot=np.array([refit([stats[j] for j in rng.integers(600,size=600)]) for _ in range(100)])
np.savez_compressed('bootstrap.npz',coeff=boot,fit=c)
print('sign agreement',np.mean((boot[:,2]*c[2])>0,axis=0))
def solve(G,b):
 a=np.sqrt(np.maximum(G.diagonal(),1e-18))
 return np.linalg.solve(G/a[:,None]/a+.001*np.eye(len(a)),b/a)/a
eng=c.copy();eng[2]=solve(sum(s['energyG'] for s in stats),sum(s['energyb'] for s in stats))
ad=solve(sum(np.kron(np.outer([1,s['ctx']],[1,s['ctx']]),s['gen_G0']+s['gen_G1']) for s in stats),sum(np.kron([1,s['ctx']],s['gen_b0']+s['gen_b1']) for s in stats)).reshape(2,44)
rows=[];full=np.load('qo2_weights.npz')['qo2']
for i,d in read('extra'):
 f,_=featurize(d);n=d['n'];e,M,u=f['e'],f['M'],f['u']
 ca=c.copy();ca[2]=ad[0]+context(f)*ad[1]
 for label,k in [('linear',None),('matched',c),('energy',eng),('adaptive',ca),('full',full)]:
  if k is None:
   F=d['B']+alpha*(d['B']-d['A']);D=occ_density(F,n)
  else:
   F,D=predict(e,M,n,k);F=u@F@u.T;D=u@D@u.T
  gap=lambda A:np.diff(np.linalg.eigvalsh(A)[n-1:n+1])[0]*EV
  row=dict(id=i,model=label,gap=abs(gap(F)-gap(d['T'])),density=np.linalg.norm(D-d['D']),fock=np.mean(abs(F-d['T']))*EV*1000)
  if label=='full':
   row.update(before=abs(fixed_gap(e,M,n,k)[2]),after=abs(gap_attribution(e,M,n,k)[2]))
  rows.append(row)
df=pd.DataFrame(rows);df.to_csv('matched.csv',index=False);print(df.groupby('model').mean(),df[['before','after']].max(),(df.before>=1e-6).sum())
