"""Native component differential; controlled fixtures for the affected methods."""
import sys, types, pathlib, unittest, json, hashlib
from unittest import mock
root=pathlib.Path(sys.argv[1]); destination=pathlib.Path(sys.argv[2]);sys.path.insert(0,str(root))
import numpy as np, pandas as pd
from openquake.hazardlib.gsim.bayless_abrahamson_2018 import BaylessAbrahamson2018
from openquake.hazardlib.gsim.aristeidou_2024 import AristeidouEtAl2024, AristeidouEtAl2024Geomean, AristeidouEtAl2024RotD100
from openquake.hazardlib.imt import from_string, EAS
from openquake.risklib import scientific
from openquake.baselib.general import DictArray
from openquake.hazardlib.truncated_mvn import TruncatedMVN
summary={'cases':{},'references':{}}
output={}
rng=np.random.default_rng(58)
def save(k,a):
 a=np.asarray(a); assert not np.any(np.isnan(a)) if a.dtype.fields is None else True
 output[k]=a.copy(); summary['cases'][k]={'shape':a.shape,'dtype':str(a.dtype),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}

# E2: entire conditioned() function, actual inputs contract, mocked conditioning supplier.
from openquake.hazardlib.calc import conditioned_gmfs
ecount=0
for m in (1,3):
 for n in (0,1,11,100):
  for e in (0,1,5,100):
   for trunc in (0.,2.):
    vals=rng.normal(size=(m,n,1)); cond=types.SimpleNamespace(g=4,inp=types.SimpleNamespace(imts_Y=range(m)),get_mu_tau_phi=lambda k,*args:(vals[k],None,None,''));computer=types.SimpleNamespace(E=e*2,M=m,N=n,tlw=trunc,tlb=trunc,cmaker=types.SimpleNamespace(gsims=[1,2]),_compute_mvn=lambda mu,ta,ph,E:mu+np.arange(E)[None,:]);
    with mock.patch.object(conditioned_gmfs, 'use_joint_conditioning', return_value=False):
     a=conditioned_gmfs.conditioned(computer,cond,None)[4]
    save('conditioned_'+str(ecount),a);ecount+=1

assert len(output)==64,len(output)
destination.mkdir(parents=True,exist_ok=True)
np.savez_compressed(destination/'outputs.npz',**output)
(destination/'summary.json').write_text(json.dumps(summary,indent=2))
print('Exact arrays',len(output),'references',len(summary['references']))
