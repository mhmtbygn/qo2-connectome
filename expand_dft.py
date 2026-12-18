from physics_pilot import run
import json,pandas as pd
from multiprocessing import Pool
if __name__=='__main__':
 data=json.load(open('extra.json'))
 with Pool(5) as pool:
  with open('validation/dft_new.csv','w') as out:
   for j,rows in enumerate(pool.imap(run,[(x,'B3LYP') for x in data[30:]])):
    pd.DataFrame(rows).to_csv(out,index=False,header=j==0)
    out.flush()
 a=pd.read_csv('qo2_results/pilot_B3LYP.csv')
 b=pd.read_csv('validation/dft_new.csv')
 d=pd.concat([a,b])
 assert d.id.nunique()==150 and len(d)==600
 d.to_csv('validation/dft_150.csv',index=False)
