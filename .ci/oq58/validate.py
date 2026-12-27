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

# E3: entire strip_zeros function with real DataFrame and both indexing branches.
from openquake.hazardlib.calc.gmf import GmfComputer
gmfcount=0
for n in (1,3,20):
 for e in (1,3,15):
  for m in (1,3):
   for subset in (False,True):
    events=np.arange(e,dtype='uint32')+10; sites=np.arange(n,dtype='uint32')*2;rlz=np.zeros(e,dtype='uint32');indices=np.arange(e)[::-1] if subset else None
    obj=types.SimpleNamespace(ctx=types.SimpleNamespace(sids=sites),eid=events,rlz=rlz,rlzs=np.array([0],dtype='uint32'),gmv_fields=['gmv_'+str(i) for i in range(m)],cmaker=types.SimpleNamespace(oq=types.SimpleNamespace(minimum_intensity={},sec_imts=[])))
    gmv=rng.random((n,m,e)).astype('f4');gmv[::2,:,::2]=0
    df=GmfComputer.strip_zeros(obj,{'gmv':[gmv]},indices);save('gmf_'+str(gmfcount),df.to_records(index=False));gmfcount+=1
# Additional real strip_zeros cases: true event subsets, multiple realizations,
# zero events/sites, secondary-peril filter and nontrivial identifier order.
for n in (0,1,9):
 for ids in (np.array([],dtype=int),np.array([4]),np.array([6,1,3]),np.arange(7)):
  e=len(ids); m=2; sites=np.arange(n,dtype='uint32')*7+3
  obj=types.SimpleNamespace(ctx=types.SimpleNamespace(sids=sites),eid=np.array([51,13,91,8,103,32,25],dtype='uint32'),rlz=np.array([2,1,0,2,1,0,2],dtype='uint32'),rlzs=np.array([0,1,2],dtype='uint32'),gmv_fields=['gmv_0','gmv_1'],cmaker=types.SimpleNamespace(oq=types.SimpleNamespace(minimum_intensity={'Disp':.3},sec_imts=['SP_Disp'])))
  gmv=rng.random((n,m,e)).astype('f4');gmv[::2,:,::2]=0
  sec=rng.random(n*e).astype('f4')
  df=GmfComputer.strip_zeros(obj,{'gmv':[gmv],'SP_Disp':[sec]},ids);save('gmf_'+str(gmfcount),df.to_records(index=False));gmfcount+=1

assert len(output)==48,len(output)
destination.mkdir(parents=True,exist_ok=True)
np.savez_compressed(destination/'outputs.npz',**output)
(destination/'summary.json').write_text(json.dumps(summary,indent=2))
print('Exact arrays',len(output),'references',len(summary['references']))
