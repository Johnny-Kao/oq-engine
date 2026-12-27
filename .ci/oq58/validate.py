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

# C/H: actual GMPE classes; all existing CSV fixture rows and IMTs.
files=root/'openquake/hazardlib/tests/gsim/data'; gcount=0
for family,model,pattern in [('BA18',BaylessAbrahamson2018(),'*.csv'),('ASO24',AristeidouEtAl2024(),'ASO24_ROTD50_*.csv'),('ASO24',AristeidouEtAl2024Geomean(),'ASO24_GEOMEAN_*.csv'),('ASO24',AristeidouEtAl2024RotD100(),'ASO24_ROTD100_*.csv')]:
 if family != 'ASO24': continue
 for path in sorted((files/family).glob(pattern)):
  df=pd.read_csv(path);pars=[c for c in df if c.startswith(('rup_','dist_','site_'))];imcols=[c for c in df if c not in pars+['result_type','damping']]; imts=[from_string(c.upper() if not c.startswith(('Sa_avg','AvgSA','SDi')) else c) for c in imcols];ctx=np.rec.fromarrays([df[c].to_numpy(dtype=np.float64) for c in pars],names=[c.split('_',1)[1] for c in pars]);arr=np.zeros((4,len(imts),len(ctx)));model.compute(ctx,imts,*arr)
  save(path.stem,arr); rtype=df.result_type.iloc[0]; idx={'MEAN':0,'TOTAL_STDDEV':1,'INTER_EVENT_STDDEV':2,'INTRA_EVENT_STDDEV':3}[rtype]; actual=np.exp(arr[idx].T) if idx==0 else arr[idx].T; expected=df[imcols].to_numpy(); err=np.abs(actual/expected*100-100);tol=(.1 if 'LOWESS' in path.name or 'STD' in path.name else .8) if family=='BA18' else .4
  summary['references'][path.name]={'rows':len(ctx),'imts':len(imts),'max_discrepancy_percent':float(np.nanmax(err)),'native_tolerance_percent':tol,'above_tolerance':int(np.sum(err>tol))};gcount+=1

assert len(output)==12,len(output)
destination.mkdir(parents=True,exist_ok=True)
np.savez_compressed(destination/'outputs.npz',**output)
(destination/'summary.json').write_text(json.dumps(summary,indent=2))
print('Exact arrays',len(output),'references',len(summary['references']))
