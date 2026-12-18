"""CPU-sized, independent PhiSNet adaptation following Unke et al. (2021), eqs. 6,11–19.
L<=2, equal-order linear layers without selfmix, shared shell readouts, fixed SiLU.
Requires torch, e3nn. Predicts residuals in the real PySCF s,p frame."""
import torch
from torch import nn
from e3nn import o3
import math
F=8; K=16
# A feature bank has layout [entity,9,F] with real harmonics l=0,1,2.
degree=torch.tensor([0,1,1,1,2,2,2,2,2])
def sl(l):return slice(l*l,(l+1)**2)
class Linear(nn.Module):
 def __init__(self):
  super().__init__();self.W=nn.Parameter(torch.randn(3,F,F)/math.sqrt(F));self.b=nn.Parameter(torch.zeros(1,1,F))
 def forward(self,x):
  return torch.cat([x[:,sl(l)]@self.W[l]+(self.b if not l else 0) for l in range(3)],1)
def act(x):return x*torch.sigmoid(x[:,:1])
class Res(nn.Module):
 def __init__(self):
  super().__init__();self.a=Linear();self.b=Linear()
 def forward(self,x):return x+self.b(act(self.a(act(x))))
class Pair(nn.Module):
 def __init__(self):
  super().__init__()
  self.paths=[(i,j,k) for i in range(3) for j in range(3) for k in range(abs(i-j),min(i+j,2)+1)]
  self.w=nn.Linear(K,len(self.paths)*F,bias=False)
  for i,j,k in self.paths:self.register_buffer(f'C{i}{j}{k}',o3.wigner_3j(i,j,k)*math.sqrt(2*k+1))
 def forward(self,x,y,g):
  ws=self.w(g).view(len(x),-1,F);u=[0,0,0]
  for a,(i,j,k) in enumerate(self.paths):
   h=(x[:,sl(i),None,:]*y[:,None,sl(j),:]).flatten(1,2)
   u[k]=u[k]+(getattr(self,f'C{i}{j}{k}').flatten(0,1).T@h)*ws[:,a:a+1]
  return torch.cat(u,1)
class Branch(nn.Module):
 def __init__(self):
  super().__init__();self.r=Res();self.lin=Linear()
 def forward(self,x):return self.lin(act(self.r(x)))
def sumat(y,i,n):return y.new_zeros(n,9,F).index_add(0,i,y)
class Block(nn.Module):
 def __init__(self):
  super().__init__();self.t=Res();self.c=Branch();self.n=Branch();self.v=Branch();self.x=Res();self.y=Res()
  self.Y=nn.Parameter(torch.randn(3,F));self.Y2=nn.Parameter(torch.randn(3,F))
  self.rad=nn.Linear(K,3*F,bias=False);self.p=Pair()
 def forward(self,x,i,j,g,Y):
  t=self.t(x);n=self.n(t)[j];h=n[:,:1]*self.rad(g).view(-1,3,F)[:,degree]*Y*self.Y[degree]
  v=self.v(self.c(t)+sumat(h+self.p(n,Y*self.Y2[degree],g),i,len(t)))
  z=self.x(t+v)
  return z,self.y(z)
class Read(nn.Module):
 def __init__(self):
  super().__init__();self.res=Res();self.s=nn.Linear(F,5);self.v=nn.Linear(F,5,bias=False);self.d=nn.Linear(F,1,bias=False)
  for l in (0,1,2):self.register_buffer('C'+str(l),o3.wigner_3j(1,1,l).flatten(0,1))
 def forward(self,x):
  x=self.res(x);s=self.s(x[:,0]);v=self.v(x[:,1:4]);d=self.d(x[:,4:])[:,:,0]
  pp=(s[:,4:]@self.C0.T+v[:,:,4]@self.C1.T+d@self.C2.T).view(-1,3,3)
  return torch.cat([torch.cat([s[:,:4].reshape(-1,2,2),v[:,:,:2].transpose(1,2)],2),torch.cat([v[:,:,2:4],pp],2)],1)
class Phi(nn.Module):
 def __init__(self):
  super().__init__()
  self.embedding=nn.Embedding(10,F);self.el=nn.Linear(4,F,bias=False)
  self.register_buffer('desc',torch.tensor([[z,min(z,2),min(2,max(0,z-2)),max(0,z-4)] for z in range(10)],dtype=torch.float32))
  self.mods=nn.ModuleList([Block() for _ in range(3)])
  self.c=Res();self.n=Res();self.rad1=nn.Linear(K,3*F,bias=False);self.rad2=nn.Linear(K,3*F,bias=False)
  self.pair=Pair();self.diag=Read();self.off=Read()
  self.gamma=nn.Parameter(torch.tensor(-.4));self.register_buffer('comb',torch.tensor([math.comb(K-1,k) for k in range(K)]))
 def forward(self,rows):
  z=torch.tensor([dict(H=1,C=6,N=7,O=8,F=9)[s] for r in rows for s in r['z']])
  pos=torch.cat([torch.as_tensor(r['r'],dtype=torch.float32) for r in rows])/0.529177210903
  sizes=[len(r['z']) for r in rows];groups=torch.repeat_interleave(torch.arange(len(rows)),torch.tensor(sizes))
  i,j=torch.where((groups[:,None]==groups[None,:])&~torch.eye(len(z),dtype=torch.bool))
  dr=pos[j]-pos[i];r=dr.norm(dim=1,keepdim=True)
  Y=o3.spherical_harmonics([0,1,2],dr,normalize=True,normalization='norm').unsqueeze(-1)
  a=torch.exp(-nn.functional.softplus(self.gamma)*r);k=torch.arange(K)
  g=self.comb*a**(K-1-k)*(1-a)**k*torch.exp(-r*r/(225-r*r).clamp_min(1e-6))
  x=torch.zeros(len(z),9,F);x[:,0]=(self.embedding(z)+self.el(self.desc[z]))/4
  f=0
  for mod in self.mods:x,y=mod(x,i,j,g,Y);f=f+y
  c=self.c(f);n=self.n(f)[j]
  a=n*self.rad1(g).reshape(-1,3,F)[:,degree];b=n*self.rad2(g).reshape(-1,3,F)[:,degree]
  D=self.diag(c+sumat(a,i,len(z)))
  O=self.off(self.pair(c[i],c[j],g)+sumat(b,i,len(z))[i]-b)
  out=[];u=v=0
  for row,m in zip(rows,sizes):
   w=m*(m-1);M=O.new_zeros(m,m,5,5);idx=torch.arange(m)
   M[idx,idx]=D[u:u+m];M[i[v:v+w]-u,j[v:v+w]-u]=O[v:v+w]
   mask=[5*h+l for h,s in enumerate(row['z']) for l in range(1 if s=='H' else 5)]
   G=M.permute(0,2,1,3).reshape(5*m,5*m)[mask][:,mask];out.append(G+G.T)
   u+=m;v+=w
  return out
