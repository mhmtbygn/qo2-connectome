"""Predict from cache ID or XYZ (neutral singlet RHF/STO-3G, optional PySCF)."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse,json,numpy as np
from pathlib import Path
from omni import dictionary,predict,EV

def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True);g.add_argument('--id',type=int);g.add_argument('--xyz',type=Path);p.add_argument('--output',default='omni_prediction.npz');p.add_argument('--model',default='omni44',choices=['dual26','omni44','omni44_matrix']); a=p.parse_args()
    if a.id is not None:
        rows=sum([json.load(open(x+'.json')) for x in ['small','large','extra']],[]); row=next(x for x in rows if x[0]==a.id); _,z,xyz,_=row
        with np.load(f'cache/{a.id}.npz') as f: A,B,ids,n=[f[k] for k in ['A','B','ids','n']]
        X=Y=None
    else:
        from engine import setup,steps
        lines=a.xyz.read_text().splitlines(); nat=int(lines[0]); data=[l.split() for l in lines[2:2+nat]]; assert len(data)==nat
        z=''.join(x[0] for x in data); xyz=np.array([[float(v) for v in x[1:4]] for x in data]); assert set(z)<=set('HCNOF') and len(z)==nat
        mf,X,Y,n=setup(z,xyz); A,B=steps(mf,X,n); ids=np.repeat(np.arange(nat),np.diff(mf.mol.aoslice_by_atom()[:,2:],axis=1).ravel())
    n=int(n); e,u=np.linalg.eigh(B); M=u.T@dictionary(A,B,ids,z,xyz,n)@u
    with np.load('omni_results/weights.npz') as f: c=f[a.model]
    F,D,K,H,shift=predict(e,M,n,c,True); F=u@F@u.T; D=u@D@u.T; eig=np.linalg.eigvalsh(F); result=dict(F=F,D=D,eigenvalues=eig,ids=ids,n=n,gap_eV=(eig[n]-eig[n-1])*EV,sector_shift=shift)
    if X is not None: result.update(F_AO=Y@F@Y,D_AO=X@D@X,S=Y@Y)
    np.savez(a.output,**result); print('HOMO-LUMO gap (eV):',result['gap_eV'],'; orthogonal trace:',np.trace(D),'; output:',a.output)
if __name__=='__main__':main()
