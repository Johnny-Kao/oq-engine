import json
import benchmark as b
results={}
for size in ('small','large'):
    case='truncated_mvn:'+size
    record=b.measure(case)
    results[case]=record
    print(case,json.dumps({k:v for k,v in record.items() if k!='samples'}),flush=True)
    (b.HERE/'t3-results.json').write_text(json.dumps(results,indent=2))
import p56_attribution as p
for label,shapes in (('mean',[(12,10000),(64,100000)]),('scale',[(12,12),(512,512)]),('jacobian',[(12,12),(512,512)])):
    for x,y in shapes:
        key=f'{label}:{x}x{y}'
        record=p.micro(label,x,y)
        results[key]=record
        print('MICRO',key,json.dumps({k:v for k,v in record.items() if k!='raw'}),flush=True)
        (b.HERE/'t3-results.json').write_text(json.dumps(results,indent=2))
