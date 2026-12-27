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

# A: actual method and rescale, actual scientific module and vulnerability function.
from openquake.risklib.riskmodels import RiskModel
rng=np.random.default_rng(58)
himls=np.array([.01,.08,.17,.26,.36,.55,.7]);hcurve=np.array([.99,.96,.89,.82,.7,.4,.01]);imtls=DictArray({'PGA':himls});acount=0
for distr in ('LN','BT'):
 for covs in ([.5,.3,.2,.1],[0.,0.,0.,0.]):
  vf=scientific.VulnerabilityFunction('VF','PGA',[.1,.2,.4,.6],[.05,.08,.2,.4],covs,distr);vf.init();ratios=tuple(vf.mean_loss_ratios_with_steps(2))
  for loss in ('structural','occupants'):
   model=types.SimpleNamespace(risk_functions={'groundshaking':{loss:vf}},loss_ratios={loss:ratios},hazard_imtls=imtls,risk_investigation_time=1,investigation_time=50)
   for n in (1,2,7,101,1000):
    for dt in ('float32','float64','int64'):
     val=(rng.random(n)*1000).astype(dt); assets=pd.DataFrame({'occupants_avg' if loss=='occupants' else 'value-'+loss:val});a=RiskModel.classical_risk(model,'groundshaking',loss,assets,hcurve); assert a.flags.writeable and a.flags.owndata;save('risk_'+str(acount),a); acount+=1

assert len(output)==120,len(output)
destination.mkdir(parents=True,exist_ok=True)
np.savez_compressed(destination/'outputs.npz',**output)
(destination/'summary.json').write_text(json.dumps(summary,indent=2))
print('Exact arrays',len(output),'references',len(summary['references']))
