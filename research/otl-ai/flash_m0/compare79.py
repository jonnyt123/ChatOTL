"""Compare all exact fingerprints; same-vendor matches do not establish portability."""
import json
import pathlib
import sys
def require(ok,msg):
    if not ok:raise ValueError(msg)
def reconcile(a,b):
    for z in (a,b):
        require(z['optimizer_updates']==z['training_admission']==z['final_evaluation_admission']==0 and z['promotion'] is False,'read-only')
        require(len(z['cases'])==16 and all(c['weights_unchanged'] and c['optimizer_updates']==0 for c in z['cases'].values()),'case coverage')
    require(a['profile']==b['profile'] and a['trace']==b['trace'] and a['indices']==b['indices'] and a['cases'].keys()==b['cases'].keys(),'matched scope')
    results={}
    for k,x in a['cases'].items():
        y=b['cases'][k]
        require(all(x[f]==y[f] for f in ('inputs','initial','rng_before','rng_after')),'input or RNG divergence')
        require(x['operators'].keys()==y['operators'].keys(),'operator coverage')
        ops=[op for op in x['operators'] if x['operators'][op]!=y['operators'][op]]
        fields=[f for f in x if x[f]!=y[f]]
        results[k]=dict(first_operator=ops[0] if ops else None,operators=ops,different_fields=fields)
    return dict(matches=all(not z['different_fields'] for z in results.values()),cases=results)
if __name__=='__main__':
    a,b=map(pathlib.Path,sys.argv[1:3])
    cpu=[(z/'cpu.txt').read_text() for z in (a,b)]
    vendors=[next(x.split(':',1)[1].strip() for x in s.splitlines() if x.startswith('Vendor ID:')) for s in cpu]
    models=[next(x.split(':',1)[1].strip() for x in s.splitlines() if x.startswith('Model name:')) for s in cpu]
    profiles={p:reconcile(*(json.loads((z/(p+'.json')).read_bytes()) for z in (a,b))) for p in ('controlled','portable')}
    result=dict(vendors=vendors,models=models,cross_vendor=vendors[0]!=vendors[1],profiles=profiles,
                portable_preflight_qualified=vendors[0]!=vendors[1] and profiles['portable']['matches'],
                sustained_reproduction_qualified=False,optimizer_updates=0,training_admission=0,promotion=False)
    pathlib.Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+'\n')
    print('F79_DIAGNOSTIC_COMPARISON',json.dumps({k:v['matches'] for k,v in profiles.items()}),vendors,flush=True)
