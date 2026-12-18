"""Select on development counts alone. Compare against the same shift without learned insertion."""
import pandas as pd,json
x=pd.read_csv('validation/solver_screen.csv')
assert x.id.nunique()==100 and len(x)==1500
s=x.groupby(['blend','shift']).agg(k=('builds','mean'),ok=('converged','all'),err=('error',lambda e:abs(e).max())).reset_index()
print(s)
w=s[(s.blend>0)&s.ok&(s.err<1e-7)].sort_values(['k','shift','blend']).iloc[0]
arms=[[0,0]]
if w['shift']!=0:arms+=[[0,float(w['shift'])]]
arms+=[[float(w.blend),float(w['shift'])]]
json.dump(dict(arms=arms,reps=3),open('validation/solver_choice.json','w'),indent=2)
