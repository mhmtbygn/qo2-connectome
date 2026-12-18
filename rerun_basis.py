import qo2_basis as qb
import json,time,sys
from multiprocessing import Pool
from pathlib import Path
if __name__=='__main__':
 rows=qb.rows_by_id()
 plan=json.load(open('qo2_results/basis/basis_plan.json'))
 out=qb.tagdir('def2-svp','RHF');out.mkdir(exist_ok=True,parents=True)
 jobs=[(tag,i,rows[i][1],rows[i][2],'def2-svp','RHF',str(out)) for tag in ['test8','test9','train'] for i in plan[tag]]
 t=time.time()
 with Pool(int(sys.argv[1]),maxtasksperchild=20) as pool:
  for j,(p,s) in enumerate(pool.imap_unordered(qb.reference,jobs)):
   if j%10==0 or s not in ('ok','cached'):print(j,p,s,time.time()-t,flush=True)
