"""Signed block motifs and sector-preserving orbital transport. Orthogonal AO, Hartree."""
import numpy as np
from scipy.linalg import expm, svd
from itertools import combinations
from legacy_dictionary import motifs as legacy
EV=27.211386245988

def sym(x): return (x+x.T)/2

def state(H,n):
    e,u=np.linalg.eigh(sym(H)); return e,u[:,:n]@u[:,:n].T

def diag(x,ids): return x*(ids[:,None]==ids)

def fourth_paths(V,ids):
    """Four-step closed walks partitioned by number of distinct atom labels."""
    D=diag(V@V,ids); two=np.zeros_like(V); nested=np.zeros_like(V)
    groups=[np.flatnonzero(ids==i) for i in np.unique(ids)]
    for i,I in enumerate(groups):
        for j,J in enumerate(groups):
            if i==j: continue
            W=V[np.ix_(I,J)]; R=W@W.T
            two[np.ix_(I,I)]+=R@R
            nested[np.ix_(I,I)]+=W@D[np.ix_(J,J)]@W.T
    three=sym(D@D+nested-2*two)
    return np.stack([sym(two),three,sym(diag(V@V@V@V,ids)-two-three)])

def dictionary(A,B,ids,z,xyz,n):
    U=B-A; loc=ids[:,None]==ids; V=B*~loc; J=U*~loc
    dist=np.linalg.norm(np.asarray(xyz)[:,None]-np.asarray(xyz)[None,:],axis=2)
    w=np.exp(-(dist/2.)**2)[ids[:,None],ids]
    _,P=state(B,n); L=P*~loc
    extra=[*fourth_paths(V,ids),*fourth_paths(J,ids),*fourth_paths(V*w,ids),
           diag(V@V@V,ids),diag(J@J@J,ids),diag(L@L@L,ids),
           sym(V@L)*~loc,sym(J@L)*~loc,sym(V@J@L),U*w,U*(1-w),sym(V@L@V)]
    return np.concatenate([legacy(A,B,ids,z),np.stack(extra)])

def target_rotation(u,T,n):
    _,v=np.linalg.eigh(sym(T)); W=u.T@v[:,:n]; a,b,ct=svd(W[:n],full_matrices=False)
    sinvec=W[n:]@ct.T; s=np.linalg.norm(sinvec,axis=0)
    angles=np.arctan2(s,np.clip(b,0,1)); f=np.divide(angles,s,out=np.ones_like(s),where=s>1e-12)
    if np.min(b)<1e-8: raise ValueError('principal angle chart singular')
    K=np.zeros((len(u),len(u))); K[n:,:n]=(sinvec*f)@a.T; K[:n,n:]=-K[n:,:n].T
    return K

def prepare(row,cache='cache'):
    from pathlib import Path
    i,z,r,_=row
    with np.load(Path(cache)/f'{i}.npz') as f: d=dict(f)
    if not d['ok']: raise ValueError('unconverged reference')
    n=int(d['n']); e,u=np.linalg.eigh(sym(d['B'])); M=u.T@dictionary(d['A'],d['B'],d['ids'],z,r,n)@u
    T=u.T@d['T']@u; K=target_rotation(u,d['T'],n); R=expm(K); S=R.T@T@R-np.diag(e)
    stats=[]
    for X,y in [(M[:,:n,:n],S[:n,:n]),(M[:,n:,n:],S[n:,n:]),(M[:,n:,:n],K[n:,:n])]:
        X=X.reshape(len(X),-1); stats.append((X@X.T/y.size,X@y.ravel()/y.size))
    t=np.linalg.eigvalsh(T); X=np.stack([M[:,n-1,n-1],M[:,n,n]],axis=0)
    return dict(row=row,n=n,e=e,u=u,M=M,T=T,D=u.T@d['D']@u,stats=stats,frontX=X,fronty=t[[n-1,n]]-e[[n-1,n]],ids=d['ids'])

def fit(data,p=44,ridge=1e-4,front=0):
    out=[]
    for j in range(3):
        G=sum(d['stats'][j][0][:p,:p] for d in data)/len(data); b=sum(d['stats'][j][1][:p] for d in data)/len(data)
        if j<2 and front:
            X=np.stack([d['frontX'][j,:p] for d in data]); y=np.array([d['fronty'][j] for d in data]); G+=front*(X.T@X)/len(data); b+=front*(X.T@y)/len(data)
        scale=np.sqrt(np.maximum(np.diag(G),1e-18)); Gn=G/scale[:,None]/scale; bn=b/scale
        out.append(np.linalg.solve(Gn+ridge*np.eye(p),bn)/scale)
    return np.stack(out)

def predict(e,M,n,c,parts=False):
    M=M[:c.shape[1]]; H=np.diag(e); K=np.zeros_like(H)
    H[:n,:n]+=np.einsum('i,ijk->jk',c[0],M[:,:n,:n]); H[n:,n:]+=np.einsum('i,ijk->jk',c[1],M[:,n:,n:])
    K[n:,:n]=np.einsum('i,ijk->jk',c[2],M[:,n:,:n]); K[:n,n:]=-K[n:,:n].T
    a=np.linalg.eigvalsh(H[:n,:n])[-1]; b=np.linalg.eigvalsh(H[n:,n:])[0]; shift=max(0.,(a-b+1e-7)/2)
    H[:n,:n]-=shift*np.eye(n); H[n:,n:]+=shift*np.eye(len(e)-n)
    R=expm(K); F=sym(R@H@R.T); D=2*R[:,:n]@R[:,:n].T
    return (F,D,K,H,shift) if parts else (F,D)

def density_xai(K,terms,n,order=32):
    # The commutator is linear in D: integrate the density once, then apply
    # every term. This is the same quadrature, not a new approximation.
    x,w=np.polynomial.legendre.leggauss(order); meanD=np.zeros_like(K)
    for t,a in zip((x+1)/2,w/2):
        R=expm(t*K); meanD+=a*(2*R[:,:n]@R[:,:n].T)
    return terms@meanD-meanD@terms

def resolvent_walk(H,ids,z,tol=1e-3,max_order=20):
    """Certified for the supplied H only, not for the unknown reference."""
    if abs(z.imag)==0: raise ValueError('nonreal z required')
    A=z*np.eye(len(H))-H; G0=np.zeros_like(A,dtype=complex)
    for i in np.unique(ids):
        I=np.flatnonzero(ids==i); G0[np.ix_(I,I)]=np.linalg.inv(A[np.ix_(I,I)])
    W=G0@(H-diag(H,ids)); term=G0.copy(); G=term.copy()
    for k in range(max_order+1):
        bound=np.linalg.norm(np.eye(len(H))-A@G,'fro')/abs(z.imag)
        if bound<=tol: return G,bound,k,True
        if k<max_order: term=W@term; G+=term
    return G,bound,max_order,False

def mobius_resolvent(H,ids,z,max_atoms=8):
    atoms=list(np.unique(ids)); inc={}
    if len(atoms)>max_atoms: raise ValueError('subset expansion limited to small systems')
    for k in range(1,len(atoms)+1):
        for C in combinations(atoms,k):
            I=np.flatnonzero(np.isin(ids,C)); G=np.zeros(H.shape,complex); G[np.ix_(I,I)]=np.linalg.inv(z*np.eye(len(I))-H[np.ix_(I,I)])
            for j in range(1,k):
                for T in combinations(C,j): G-=inc[T]
            inc[C]=G
    return inc
