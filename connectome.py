"""Figure 6. Run inside QO2_XS."""
import qo2_model as q,omni,numpy as np,pandas as pd
from pathlib import Path
from itertools import combinations
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch,Circle
from matplotlib.path import Path as Curve
V=Path('validation');d=q.load_ref(V/'qm9_129649.npz');f,_=q.featurize(d)
c=np.load('qo2_weights.npz')['qo2'];n=d['n'];u=f['u'];M=f['M']
F,D,K,_,_=q.predict(f['e'],M,n,c,parts=True)
P=omni.density_xai(K,q.generator_terms(c,M,n),n)
base=2*u[:,:n]@u[:,:n].T
A=u@F@u.T;B=d['B'];H=u@D@u.T
parts=u@P@u.T
np.testing.assert_allclose(parts.sum(0),H-base,atol=1e-12)
z=d['z'];ids=d['ids'];names=[s+str(i+1) for i,s in enumerate(z)]
def norm(a):return np.linalg.norm(a)
rows=[]
for i,j in combinations(range(len(z)),2):
 block=lambda x:x[np.ix_(ids==i,ids==j)]
 delta=block(H-base);w=norm(delta)
 terms=np.array([np.sum(block(x)*delta)/w if w else 0 for x in parts])
 assert abs(terms.sum()-w)<1e-12
 rows.append([names[i]+'–'+names[j],i,j,1000*q.EV*(norm(block(A))-norm(block(B))),1000*(norm(block(H))-norm(block(base))),1000*w,*list(terms*1000)])
t=pd.DataFrame(rows,columns=['pair','i','j','F_meV','D_milli','delta_norm_milli']+['term%d'%i for i in range(1,45)])
t.to_csv(V/'connectome_edges.csv',index=False)
h=t[(t.i<9)&(t.j<9)];top=h.nlargest(5,'delta_norm_milli')
print(h.loc[h.F_meV.abs().idxmax(),:][:6],h.loc[h.D_milli.abs().idxmax(),:][:6],top.iloc[:,:6])
fig=plt.figure(figsize=(7.4,6.05));blue='#18629b';red='#bc461f';ink='#172f43'
def txt(x,y,s,size=9,cl=ink,**kw):fig.text(x,y,s,fontsize=size,color=cl,**kw)
theta=np.pi/2-np.arange(9)*2*np.pi/9
xy=np.array([np.cos(theta),np.sin(theta)]).T
for k,(col,title) in enumerate([('F_meV','a   Fock blocks (meV)'),('D_milli','b   Density blocks (×10⁻³)')]):
 off=k*.5;ax=fig.add_axes([off+.047,.465,.406,.406*7.4/6.05]);ax.set(xlim=(-1.24,1.24),ylim=(-1.24,1.24));ax.axis('off')
 txt(off+.03,.951,title,11,weight='bold')
 ax.add_patch(Circle((0,0),1,fc='#f6f8fa',ec='#ced9e2'))
 mx=h[col].abs().max()
 for row in h.loc[h[col].abs().sort_values().index].itertuples():
  e=getattr(row,col);r=abs(e)/mx
  a,b=xy[row.i],xy[row.j]
  ax.add_patch(PathPatch(Curve([a,.26*(a+b),b],[1,3,3]),fc='none',ec=red if e>0 else blue,lw=.32+6*r,alpha=.23+.75*r**.5))
 for i,(x,y) in enumerate(xy):
  ax.add_patch(Circle((x,y),.115,fc=ink,ec='white',lw=1.2))
  ax.text(x,y,names[i],ha='center',va='center',color='white',size=8.7,weight='bold')
 txt(off+.25,.472,'Largest absolute change  %.2f'%mx,8,ha='center')
txt(.29,.43,'━  Increase',9,red,weight='bold');txt(.54,.43,'━  Decrease',9,blue,weight='bold')
txt(.03,.37,'c   Contributions to the density change (×10⁻³)',10.5,weight='bold')
a=top.iloc[:,6:].values;v=np.stack([a[:,i:j].sum(1) for i,j in [(0,26),(26,35),(35,41),(41,44)]],1)
arr=np.c_[v,v.sum(1)];np.testing.assert_allclose(arr[:,-1],top.delta_norm_milli)
ax=fig.add_axes([.155,.028,.813,.26]);mx=np.max(abs(v))
for i in range(5):
 for j in range(5):
  s=arr[i,j];ax.add_patch(plt.Rectangle((j,i),1,1,fc=ink if j==4 else plt.cm.RdBu_r(.5+.46*s/mx),ec='white',lw=1.5))
  ax.text(j+.5,i+.5,('%+.2f'%s if j<4 else '%.2f'%s).replace('-','−'),ha='center',va='center',fontsize=8.8,color='white' if j==4 or abs(s)>.6*mx else ink)
ax.set(xlim=(0,5),ylim=(5,0));ax.axis('off')
for j,l in enumerate(['Inherited','Returns','Density','Distance + VLV','Total']):ax.text(j+.5,-.19,l,ha='center',color=ink,size=8.3,weight='bold')
for i,l in enumerate(top.pair):ax.text(-.07,i+.5,l,ha='right',va='center',color=ink,size=9)
for ext in ['pdf','png']:fig.savefig(V/('Figure6_Connectome.'+ext),dpi=600)
