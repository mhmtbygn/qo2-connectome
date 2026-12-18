"""Fetch three pinned upstream files and substitute two CPU graph primitives."""
from pathlib import Path
import hashlib,subprocess,sys
p=Path('qhsource');p.mkdir(exist_ok=True)
rev='594e8bad8cd0b24a207c818e09b39ccc0aebcd4d'
for name,upstream,sha in [
('functional','functional','26d0c2bfa3d28ec7540c2de3b57c960ea63c82c13f7f46443cc9fd259b52d021'),
('radial','modules/exponential_bernstein_radial_basis_functions','2aa52eeb3ae74f02caf78d11f81d046dae6ae69b5b302fdafc94ee6447a5bc70'),
('QHNet_models_QHNet','QHNet','d10a3ae4bffa61a7912750c56cf600ff022ec2a1f1a24de2b830264ee26c9e1b')]:
 data=(Path(sys.argv[1])/(name+'.py')).read_bytes() if len(sys.argv)>1 else subprocess.check_output(['curl','-fsSL','https://raw.githubusercontent.com/divelab/AIRS/'+rev+'/OpenDFT/QHNet/models/'+upstream+'.py'])
 assert hashlib.sha256(data).hexdigest()==sha
 s=data.decode().replace('from ..functional','from .functional').replace('from .modules import *','from .radial import ExponentialBernsteinRadialBasisFunctions')
 s=s.replace('from torch_cluster import radius_graph','''def radius_graph(pos, radius, batch):
    same=batch[:,None]==batch[None,:]
    d=torch.cdist(pos,pos)
    return torch.where(same & ~torch.eye(len(pos),dtype=torch.bool) & (d<radius))[::-1]'''.replace('return torch.where','return torch.stack(torch.where').replace(')[::-1]',')[::-1])'))
 s=s.replace('from torch_scatter import scatter','''def scatter(x, index, dim, dim_size):
    assert dim==0
    return x.new_zeros(dim_size,*x.shape[1:]).index_add(0,index,x)''')
 (p/(name+'.py')).write_text(s)
