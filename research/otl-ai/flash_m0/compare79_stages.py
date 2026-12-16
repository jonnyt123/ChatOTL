"""Authenticate exact stage fingerprints and isolate the first divergent primitive."""
import collections
import json
import pathlib
import sys
MODES=('expression_fp32','expression_fp64','native_primitives')
STAGES=('first_moment','second_moment','sqrt','denominator','decayed_weight','quotient','scaled_delta','candidate','stored_first','stored_second','stored_weight')
def require(ok,msg):
    if not ok:raise ValueError(msg)
def compare(a,b):
    for z in (a,b):
        require(z['optimizer_updates']==z['training_admission']==0 and z['promotion'] is False,'read-only')
        require(len(z['cases'])==36 and len(z['reference_matches'])==16,'case coverage')
    require(a['profile']==b['profile'] and a['indices']==b['indices'] and a['trace']==b['trace'] and a['cases'].keys()==b['cases'].keys(),'scope')
    require(a['native_source_sha256']==b['native_source_sha256'] and a['torch']==b['torch'],'runtime source')
    result={m:dict(first_divergence=collections.Counter(),stage_mismatches=collections.Counter(),case_mismatches=0,stored_parameter_mismatches=0) for m in MODES}
    gradient_mismatches=0
    for key,x in a['cases'].items():
        y=b['cases'][key]
        require(all(z['weights_unchanged'] and z['optimizer_updates']==0 for z in (x,y)),'case mutation')
        require(all(x[f]==y[f] for f in ('inputs','initial','rng_before','rng_after')),'input or RNG drift')
        gradient_mismatches+=x['gradients']!=y['gradients']
        for mode in MODES:
            q=result[mode]
            require(len(x['stages'][mode])==13 and x['stages'][mode].keys()==y['stages'][mode].keys(),'tensor coverage')
            drift=False
            for name,u in x['stages'][mode].items():
                v=y['stages'][mode][name]
                require(tuple(u)==tuple(v)==STAGES,'stage coverage')
                different=[k for k in STAGES if u[k]!=v[k]]
                if different:
                    drift=True
                    q['first_divergence'][different[0]]+=1
                    q['stage_mismatches'].update(different)
                    q['stored_parameter_mismatches']+=int('stored_weight' in different)
            q['case_mismatches']+=int(drift)
    return dict(modes=result,gradient_mismatches=gradient_mismatches,reference_matches=[sum(a['reference_matches'].values()),sum(b['reference_matches'].values())])
if __name__=='__main__':
    a,b=map(pathlib.Path,sys.argv[1:3])
    def cpu(root,key):
        return next(s.split(':',1)[1].strip() for s in (root/'cpu.txt').read_text().splitlines() if s.startswith(key+':'))
    vendors=[cpu(z,'Vendor ID') for z in (a,b)]
    models=[cpu(z,'Model name') for z in (a,b)]
    profiles={p:compare(*(json.loads((z/(p+'.json')).read_bytes()) for z in (a,b))) for p in ('controlled','portable')}
    qualified=vendors[0]!=vendors[1] and profiles['portable']['gradient_mismatches']==0 and profiles['portable']['modes']['expression_fp64']['case_mismatches']==0 and profiles['portable']['reference_matches']==[16,16]
    result=dict(vendors=vendors,models=models,cross_vendor=vendors[0]!=vendors[1],profiles=profiles,
        portable_extended_preflight_qualified=qualified,sustained_reproduction_qualified=False,optimizer_updates=0,training_admission=0,promotion=False)
    pathlib.Path(sys.argv[3]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('F79_STAGE_COMPARISON',json.dumps(result),flush=True)
