import json
import benchmark as b
results={}
for size in ('small','large'):
    case='conditioned_mean:'+size
    record=b.measure(case)
    results[case]=record
    print(case,json.dumps({k:v for k,v in record.items() if k!='samples'}),flush=True)
    (b.HERE/'t3-results.json').write_text(json.dumps(results,indent=2))
