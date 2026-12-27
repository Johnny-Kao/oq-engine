import json
import benchmark as b
results={}
for size in ('small','large'):
    case='gmf_index:'+size
    record=b.measure(case)
    results[case]=record
    print(case,json.dumps({k:v for k,v in record.items() if k!='samples'}),flush=True)
    (b.HERE/'t3-results.json').write_text(json.dumps(results,indent=2))
import p56_attribution as p
for label,shapes in (('indices',[(500,1000),(10000,1000)]),):
    for x,y in shapes:
        key=f'{label}:{x}x{y}'
        record=p.micro(label,x,y)
        results[key]=record
        print('MICRO',key,json.dumps({k:v for k,v in record.items() if k!='raw'}),flush=True)
        (b.HERE/'t3-results.json').write_text(json.dumps(results,indent=2))
