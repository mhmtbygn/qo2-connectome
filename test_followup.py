"""Numerical checks for the extension, using packaged small examples."""
import qo2_model as qm
import numpy as np, pandas as pd, json
from solver_xs import compact,rotate,V
def test_compressed_rotation():
 c=np.load(V/'generator.npy')
 for i,z,r,_ in json.load(open('large.json'))[:10]:
  with np.load(f'cache/{i}.npz') as f:A,B,ids,n=f['A'],f['B'],f['ids'],int(f['n'])
  r=np.array(r);M=qm.dictionary(A,B,ids,z,r,n)
  np.testing.assert_allclose(compact(A,B,z,r,ids,c),np.einsum('i,ijk->jk',c,M),atol=1e-12)
  e,u=np.linalg.eigh(B)
  _,D=qm.predict(e,u.T@M@u,n,np.stack([c*0,c*0,c]))
  np.testing.assert_allclose(rotate(A,B,n,z,r,ids,c),u@D@u.T,atol=1e-11)
def test_new_indices():
 m=json.load(open('qo2_manifest.json'))
 used=set(m['dev']+m['t8']+m['t9']+m['old8'])
 a=pd.read_csv(V/'holdout_predictions.csv')
 ids=set(a[a.group!='G2'].id.astype(int))
 assert len(ids)==256 and not ids.intersection(used)
 assert len(a[a.group=='G2'])==73
 assert len(a[(a.group=='G2')&a.new_formula])==30
def test_dft_upgrade():
 d=pd.read_csv(V/'dft_150.csv')
 assert d.groupby('id').model.nunique().eq(4).all()
 assert set(d.id)==set(json.load(open('qo2_manifest.json'))['old8'])
 assert np.isfinite(d.gap_ae).all()
def test_solver():
 t=pd.read_csv(V/'solver_held.csv')
 assert t.id.nunique()==256 and len(t)==2304
 assert t.converged.all() and t.error.abs().max()<1e-9
 assert t.groupby(['id','blend','shift']).rep.nunique().eq(3).all()
def test_refit_sto():
 a=pd.read_csv(V/'replay_sto.csv')
 assert len(a)==7071 and a.difference.abs().max()<2e-5
def test_network_pairs():
 d=pd.read_csv(V/'network_all.csv')
 assert d.groupby('id').model.nunique().eq(4).all() and len(d)==600
 assert np.isfinite(d.gap_ae).all()
def test_refit_def():
 a=pd.read_csv(V/'replay_def.csv')
 assert len(a)==800 and a[['set','id']].drop_duplicates().shape[0]==800
 assert a.difference.notna().eq(a.set.ne('train')).all()
 assert len(a[a.set=='train'])==600 and np.isfinite(a[['energy','gap']]).all().all()
 p=pd.read_csv(V/'pred_def.csv')
 assert len(p)==200 and p.gap_mae.mean().round(3)==0.393 and p.fock.mean().round(1)==29.2
def test_rotation_residual():
 a=pd.read_csv(V/'rotation.csv')
 assert a.groupby('model').id.nunique().to_dict()=={'phi':10,'qh':10}
 assert a.max_abs_hartree.max()<1e-6
def test_reference_manifest():
 for which,names,src in [('sto',['dev','old8','t8','t9','q7'],'qo2_manifest.json'),('def',['train','test8','test9'],'qo2_results/basis/basis_plan.json')]:
  m=json.load(open(src))
  data=pd.read_csv(V/f'replay_{which}.csv')
  assert set(data.set)==set(names)
  for tag in names:
   assert data.loc[data.set==tag,'id'].tolist()==m[tag]
  assert np.isfinite(data[['gap','energy']]).all().all()
def test_connectome():
 a=pd.read_csv(V/'connectome_edges.csv')
 assert len(a)==91 and (a.j<9).sum()==36
 assert a[['i','j']].drop_duplicates().shape[0]==91
 np.testing.assert_allclose(a.iloc[:,6:].sum(axis=1),a.delta_norm_milli,atol=1e-10)
 assert (a.D_milli.abs()<=a.delta_norm_milli+1e-10).all()
