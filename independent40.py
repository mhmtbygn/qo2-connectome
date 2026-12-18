"""Reduce a fitted model without changing its learned operators."""
import qo2_model as qm
import json,numpy as np
from pathlib import Path
keep=np.delete(np.arange(44),[0,1,16,41])
C=np.eye(44)[:,keep]
C[0]=C[2:12:2].sum(0)
C[1]=C[3:12:2].sum(0)/2
C[41]=C[0]+C[1]-C[42]
def reduce_weights(c):
    return c@C
def verify():
    c=np.load('qo2_weights.npz')['qo2']
    b=reduce_weights(c)
    np.savez('qo2_results/independent40.npz',weights=b,keep=keep,C=C)
    rng=np.random.default_rng(42)
    null=np.eye(44)-C@np.eye(44)[keep]
    rows=[]
    for src in ['small','large','extra']:
        for i,z,r,*_ in json.load(open(src+'.json')):
            path=Path('cache')/f'{i}.npz'
            if not path.exists():continue
            with np.load(path) as f:A,B,ids,n=f['A'],f['B'],f['ids'],int(f['n'])
            M=qm.dictionary(A,B,ids,z,r,n)
            err=np.max(abs(M-np.einsum('ij,jkl->ikl',C,M[keep])))
            e,u=np.linalg.eigh(B)
            X=u.T@M@u
            F,D=qm.predict(e,X,n,c)
            G,P=qm.predict(e,X[keep],n,b)
            rows.append([i,err,np.max(abs(F-G)),np.max(abs(D-P)),np.max(abs(reduce_weights(c+rng.normal(size=c.shape)@null)-b))])
    import pandas as pd
    df=pd.DataFrame(rows,columns=['id','dictionary','F','D','null_shift'])
    assert df.id.is_unique and df.iloc[:,1:].max().max()<1e-10
    df.to_csv('qo2_results/independent40_checks.csv',index=False)
    print(len(df),df.max())
if __name__=='__main__':verify()
