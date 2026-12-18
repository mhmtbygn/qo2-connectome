from qo2_check import run
import json,csv
with open('transfer.csv','w') as out:
 w=None
 for i,z,r,_ in sorted(json.load(open('small.json')),key=lambda x:(len(x[1]),x[0]))[:5]:
  for basis,xc in [('sto-3g',None),('6-31g',None),('6-31g(d)',None),('def2-svp',None),('def2-svp','b3lyp'),('def2-svp','pbe0')]:
   row=dict(id=i,**run(z,r,'check',basis,xc))
   if xc: row["guess"]=row["energy_mEh"]=None
   if not w:w=csv.DictWriter(out,row);w.writeheader()
   w.writerow(row);out.flush()
