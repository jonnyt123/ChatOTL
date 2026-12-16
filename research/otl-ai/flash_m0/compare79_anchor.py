"""Fixed authenticated Intel reference; require actual AMD comparison and exact portable evidence."""
import json
import pathlib
import sys
from compare79_stages import compare,require,MODES,STAGES
import itertools

PROFILES=('controlled','portable')
def load(root):
    root=pathlib.Path(root)
    def cpu(key):
        return next(s.split(':',1)[1].strip() for s in (root/'cpu.txt').read_text().splitlines() if s.startswith(key+':'))
    return dict(vendor=cpu('Vendor ID'),model=cpu('Model name'),
        profiles={p:json.loads((root/(p+'.json')).read_bytes()) for p in PROFILES})
def hex64(x):
    return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)
def validate(profile,z):
    require(z['profile']==profile and z['schema']=='F79-stage-isolation-v1','profile identity')
    require(z['optimizer_updates']==z['training_admission']==0 and z['promotion'] is False,'read-only')
    require(z['indices']==[0,1,2,2990,4096,5979] and hex64(z['trace']),'schedule identity')
    keys={f'{seed}/{i}/{stage}' for seed,i,stage in itertools.product((73031,73067),z['indices'],('initial','resume','frozen'))}
    require(set(z['cases'])==keys,'exact case identities')
    ref={f'{seed}/{i}/{stage}' for seed,i,stage in itertools.product((73031,73067),(0,2,2990,5979),('initial','frozen'))}
    require(set(z['reference_matches'])==ref and all(type(v) is bool for v in z['reference_matches'].values()),'reference coverage')
    require(z['nnpack_enabled'] is (profile=='controlled'),'NNPACK runtime')
    for c in z['cases'].values():
        require(c['weights_unchanged'] is True and c['optimizer_updates']==0,'case mutation')
        require(all(hex64(c[k]) for k in ('inputs','initial','rng_before','rng_after','loss','clip_norm')),'case fingerprints')
        require(len(c['gradients'])==13 and all(hex64(v) for v in c['gradients'].values()),'gradient fingerprints')
        require(set(c['stages'])==set(c['candidates'])==set(MODES),'arithmetic coverage')
        for mode in MODES:
            require(set(c['stages'][mode])==set(c['candidates'][mode])==set(c['gradients']),'tensor identities')
            for name,t in c['stages'][mode].items():
                require(tuple(t)==STAGES and all(hex64(v) for v in t.values()),'stage fingerprints')
                require(c['candidates'][mode][name]==[t[k] for k in ('stored_first','stored_second','stored_weight')],'candidate binding')
def qualifies(anchor,probe,comparison):
    return (anchor['vendor']=='GenuineIntel' and probe['vendor']=='AuthenticAMD'
            and comparison['gradient_mismatches']==0
            and comparison['modes']['expression_fp64']['case_mismatches']==0
            and comparison['reference_matches']==[16,16]
            and all(x==y for x,y in zip(
                [c['loss'] for c in anchor['profiles']['portable']['cases'].values()],
                [probe['profiles']['portable']['cases'][k]['loss'] for k in anchor['profiles']['portable']['cases']],strict=True)))
def run(anchor,probes):
    require(anchor['vendor']=='GenuineIntel','fixed Intel anchor')
    for a in [anchor,*probes]:
        for profile,z in a['profiles'].items():validate(profile,z)
    results=[]
    for p in probes:
        reports={profile:compare(anchor['profiles'][profile],p['profiles'][profile]) for profile in PROFILES}
        results.append(dict(vendor=p['vendor'],model=p['model'],profiles=reports,
            cross_vendor=p['vendor']!=anchor['vendor'],qualified=qualifies(anchor,p,reports['portable'])))
    cross=[z for z in results if z['cross_vendor']]
    return dict(anchor=dict(vendor=anchor['vendor'],model=anchor['model']),probes=results,
        cross_vendor_count=len(cross),portable_extended_preflight_qualified=bool(cross) and all(z['qualified'] for z in cross),
        sustained_reproduction_qualified=False,optimizer_updates=0,training_admission=0,promotion=False)
if __name__=='__main__':
    anchor,a,b,out=sys.argv[1:]
    result=run(load(anchor),[load(a),load(b)])
    pathlib.Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('F79_FIXED_ANCHOR_COMPARISON',json.dumps(result),flush=True)
