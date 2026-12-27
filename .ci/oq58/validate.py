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

# B: entire sampler, separate inputs for every instance.
bcount=0
for d in (1,2,3,7,12):
 for seed in (1,8,42):
  x=rng.normal(size=(d,d));cov=x@x.T+np.eye(d)*2;mu=rng.normal(size=d); lb=mu-2;ub=mu+3
  # d=1 original sampler may not support minimax; preserve baseline limitation.
  try:
   sampler=TruncatedMVN(mu.copy(),cov.copy(),lb.copy(),ub.copy(),seed)
   for n in (1,9,33):
    a=sampler.sample(n); assert np.all(a>=lb[:,None]) and np.all(a<=ub[:,None]);save('mvn_'+str(bcount),a); bcount+=1
  except Exception as e:
   if d!=1: raise
   summary.setdefault('baseline_boundary_errors',[]).append([d,seed,type(e).__name__,str(e)])

assert len(output)==45,len(output)
destination.mkdir(parents=True,exist_ok=True)
np.savez_compressed(destination/'outputs.npz',**output)
(destination/'summary.json').write_text(json.dumps(summary,indent=2))
print('Exact arrays',len(output),'references',len(summary['references']))
