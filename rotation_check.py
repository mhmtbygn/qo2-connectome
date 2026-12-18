"""Verify the transformation law of each predicted AO residual, with a fixed proper rotation."""
import matched_qh as q
from phi_compact import Phi
from scipy.spatial.transform import Rotation
from scipy.linalg import block_diag
import numpy as np,json,pandas as pd,torch
rows=[q.datum(x) for x in json.load(open('extra.json'))[:10]]
U=Rotation.from_rotvec([.4,-.5,.7]).as_matrix()
new=[dict(x,r=x['r']@U.T) for x in rows]
out=[]
for name in ['phi','qh']:
 m=Phi() if name=='phi' else q.QHNet(hidden_size=8,bottle_hidden_size=4,num_gnn_layers=4,radius_embed_dim=16,max_radius=12)
 m.load_state_dict(torch.load(q.V/(name+'_compact.pt'),map_location='cpu',weights_only=True));m.eval()
 fun=m if name=='phi' else lambda a:q.batch(a,m)
 with torch.no_grad():
  for d,H,G in zip(rows,fun(rows),fun(new)):
   R=block_diag(*[np.eye(1) if s=='H' else block_diag(np.eye(2),U) for s in d['z']])
   err=(G.numpy()-R@H.numpy()@R.T)/100
   out.append([name,d['id'],abs(err).max(),np.linalg.norm(err)/np.linalg.norm(H.numpy()/100)])
a=pd.DataFrame(out,columns=['model','id','max_abs_hartree','relative_frobenius'])
print(a.groupby('model').max())
a.to_csv(q.V/'rotation.csv',index=False)
