"""Prospective execution utility: matched larger-basis RHF/DFT refit on cached geometries.
Requires PySCF; results are not included or claimed until this script is executed.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import qo2_model as qm
from qo2_engine import setup,two_builds,occ_density
ROOT=Path(__file__).resolve().parent

def make_ref(row,basis,xc):
 i,z,r,_=row;mf,X,Y,n,ids=setup(z,r,basis)
 if xc!='RHF':
  from pyscf import dft
  mf=dft.RKS(mf.mol);mf.xc=xc;mf.grids.level=3;mf.conv_tol=1e-9;mf.chkfile=None
 A,B=two_builds(mf,X,n);E=mf.kernel()
 if not mf.converged:raise RuntimeError(f'Unconverged {i}')
 dm=mf.make_rdm1();T=X@mf.get_fock(dm=dm)@X
 return dict(A=A,B=B,T=T,D=Y@dm@Y,n=n,ids=ids,z=z,r=np.asarray(r),E=E)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--basis',default='def2-svp');p.add_argument('--xc',default='RHF');p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 train=json.load(open(ROOT/'small.json'));test=json.load(open(ROOT/'extra.json'));assert not ({r[0] for r in train}&{r[0] for r in test})
 def load(row):
  fn=a.out/f'{row[0]}.npz'
  if fn.exists():
   d=qm.load_ref(fn);assert str(d['basis'])==a.basis and str(d['xc'])==a.xc;return d
  d=make_ref(row,a.basis,a.xc);np.savez_compressed(fn,**d,basis=a.basis,xc=a.xc);return d
 stats=[qm.featurize(load(row))[1] for row in train];c=qm.fit(stats,ridge=.001,front=.1,lam=1);np.save(a.out/'coeff.npy',c)
 rows=[]
 for row in test:
  d=load(row);f,_=qm.featurize(d);n=f['n'];e=f['e'];B=np.diag(e);D=occ_density(B,n)
  for label,F,P in [('two_build',B,D),('refit',*qm.predict(e,f['M'],n,c))]:
   m=qm.metrics(f,F,P);rows.append(dict(id=row[0],model=label,**m,gap_ae=abs(m['gap']-m['ref_gap'])))
 pd.DataFrame(rows).to_csv(a.out/'predictions.csv',index=False)
 print(pd.DataFrame(rows).groupby('model')[['gap_ae','density','matrix']].mean())
if __name__=='__main__':main()
