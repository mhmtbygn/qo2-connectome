"""Repeat attribution on the 3,150 primary/control references once regenerated.
No training or result selection. Stops if any reference is missing.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import qo2_model as qm
import qo2_eval as qv
from multiprocessing import Pool
ROOT=Path(__file__).resolve().parent

def one(job):
 tag,i,p,c=job
 x=qv.xai_one((p,c))
 return dict(set=tag,id=i,gap_residual_eV=x['closure_g'],density_residual=x['closure_D'],charge_residual=np.max(abs(x['charge_sum'])),sector_shift_eV=x['gap_shift'],**{f'gap_occ_{j+1}':v for j,v in enumerate(x['gap_occ'])},**{f'gap_vir_{j+1}':v for j,v in enumerate(x['gap_vir'])})

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 c=np.load(ROOT/'qo2_weights.npz')['qo2'];manifest=json.load(open(ROOT/'qo2_manifest.json'));jobs=[]
 for tag in ('t8','t9','q7','old8'):
  for i in manifest[tag]:
   path=a.work/'feat'/f"{'q7' if tag=='q7' else 'qm9'}_{i}.npz"
   if not path.is_file():raise FileNotFoundError(path)
   jobs.append((tag,i,str(path),c))
 with Pool(a.workers) as pool:rows=list(pool.imap(one,jobs,chunksize=4))
 d=pd.DataFrame(rows);a.out.parent.mkdir(parents=True,exist_ok=True);d.to_csv(a.out,index=False)
 print(d.groupby('set').gap_residual_eV.agg(n='size',max_abs=lambda x:abs(x).max(),fail=lambda x:sum(abs(x)>=1e-6)))
if __name__=='__main__':main()
