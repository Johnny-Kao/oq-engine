import json
import pathlib
import numpy as np
a,b=[pathlib.Path(x) for x in ('baseline-output','candidate-output')]
sa=json.loads((a/'summary.json').read_text())
sb=json.loads((b/'summary.json').read_text())
assert sa==sb, (sa,sb)
assert all(x['above_tolerance']==0 for x in sa['references'].values())
with np.load(a/'outputs.npz') as aa,np.load(b/'outputs.npz') as bb:
    assert aa.files==bb.files
    count=0
    for k in aa.files:
        x,y=aa[k],bb[k]
        assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(), k
        count+=x.size
    print(json.dumps({'identical_arrays':len(aa.files),'elements_or_records':count,'reference_values':sum(x['rows']*x['imts'] for x in sa['references'].values()),'boundary':sa.get('baseline_boundary_errors')},indent=2))
