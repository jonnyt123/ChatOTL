"""Strict cross-runner comparison of preflight-only numerical fingerprints."""
import json
import sys

KEYS={'initial','rng_before','inference','training_forward','gradients','rng_after'}
def compare(a,b):
    for z in (a,b):
        if z['optimizer_updates']!=0 or z['training_admission']!=0 or z['promotion'] is not False:
            raise ValueError('read-only disposition')
        if set(z['results'])!={'73031','73067'} or any(set(r)!=KEYS for r in z['results'].values()):
            raise ValueError('fingerprint coverage')
        for r in z['results'].values():
            if any(len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in r.values()):
                raise ValueError('digest')
    if a['controlled']!=b['controlled']:
        raise ValueError('profile')
    if a['controlled']:
        for z in (a,b):
            e=z['environment']
            if e['mkldnn'] is not False or e['aten']!='default' or e['mkl']!='COMPATIBLE' or e['threads']!=1 or e['interop']!=1:
                raise ValueError('controlled runtime')
    differences={seed:[k for k in sorted(KEYS) if a['results'][seed][k]!=b['results'][seed][k]] for seed in a['results']}
    return dict(matches=not any(differences.values()),differences=differences,optimizer_updates=0,training_admission=0,promotion=False)

if __name__=='__main__':
    default=compare(json.loads(sys.argv[1]),json.loads(sys.argv[2]))
    controlled=compare(json.loads(sys.argv[3]),json.loads(sys.argv[4]))
    print(json.dumps(dict(default=default,controlled=controlled),sort_keys=True))
    if not controlled['matches']:
        raise SystemExit('F76 controlled numerical preflight failed')
    print('F76_PREFLIGHT_PASS zero optimizer updates; not a sustained training reproducibility claim')
