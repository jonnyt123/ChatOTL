"""Audit F82 from the three retained output directories. No training imports."""
import hashlib
import json
import sys
from pathlib import Path

import audit81
import audit82
import holdout82
import panel82
from audit82 import require

# Run, job, source commit, retained commit, prediction/report digest, tests.
PINS = {
    'fit': (49770250849,153326890028,'cd4a394bcaa93963f9ebf76d735d70d7bb6b39e6',
            '0e00c0e932fb81d60308d95121148eba19f98f51',
            '4b2aec2de8cf8336528f24f3a7645618875a15559a1abe1d76e00678c1491a02',59),
    'replay': (49770513800,153327794343,'b62fb2c5a1c94b74932de33de03451c90be80062',
               '6b7ad572a0f7abca66000e401afcf3683ae7c5fc',
               '11f1618c046dfb6e9f5607656f3c62fde2f79cb8c9805ac0ec844df22403a2e0',63),
    'symmetry': (49770894822,153329093983,'1c93d37894adf038833166b318f12759bfd240e8',
                 'a4e8223f8e4a78c63f826f01d9fa1c68094b01a0',
                 '4ccd0c8c54219b1c1bc834f035843789a7b1d156eb9b4fcd981498d934a65a9c',65),
}


def holdout():
    rows = holdout82.build()
    people = set(' '.join(holdout82.PEOPLE).split())
    verbs = {word:i for i,pair in enumerate(holdout82.VERBS) for word in pair.split()}

    def parse(text):
        words = text.lower().rstrip('.').split()
        actor,patient = [w for w in words if w in people]
        action, = [verbs[w] for w in words if w in verbs]
        if 'by' in words:
            actor,patient = patient,actor
        return (actor,action,patient),'not' in words

    require(len(set((r['a'],r['b']) for r in rows))==len(rows)==4608,'holdout size')
    for r in rows:
        facts = dict(parse(s) for s in r['a'][:-1].split('. '))
        q,negative = parse(r['b'])
        require(len(facts)==2 and r['label']==(1 if q not in facts else
                2*int(facts[q]!=negative)),'holdout semantics')
    return rows


def compare(rows,base,after):
    before = audit81.stats(rows,base)
    result = audit81.stats(rows,after)
    require(before['flips']==result['flips']==0,'order drift')
    pairs = [(x==r['label'],y==r['label']) for r,x,y in zip(rows,base,after,strict=True)]
    result.update(before=before['correct'],fixed=pairs.count((False,True)),
                  regressed=pairs.count((True,False)))
    return result


def close(root):
    runs = {}
    data = {}
    for key,(run,job,source,retained,digest,tests) in PINS.items():
        folder = root/(key+'-output')
        require((folder/'source.txt').read_text().strip()==source,'execution source')
        raw = (folder/'results.json').read_bytes()
        require(hashlib.sha256(raw).hexdigest()==digest,'retained bytes')
        data[key] = json.loads(raw)
        require(data[key]['optimizer_updates']==0 and data[key]['promotion'] is False,'scope')
        runs[key] = dict(run=run,job=job,source=source,retained=retained,sha256=digest,tests=tests)
    original = audit82.run(root/'fit-output/results.json')
    replay = dict(data['replay'])
    equations = replay.pop('replay')
    require(original==replay and equations.keys()==data['fit']['predictions'].keys(),'replication')
    require(all(z['exact']==20480 and 0<=z['residual']<1e-8 for z in equations.values()),'equations')
    require(data['symmetry']['additional_fits']==0,'additional fit')
    predictions = data['symmetry']['predictions']
    panels = dict(panel82.panels(),holdout=holdout())
    results = {}
    for arm in ('role','flash_a','flash_b'):
        base,after = [predictions[arm+'_'+k] for k in ('base','symmetric')]
        require(base.keys()==after.keys()==panels.keys(),'coverage')
        require(all(base[k]==v for k,v in data['fit']['predictions'][arm].items()),'baseline')
        scores = {k:compare(rows,base[k],after[k]) for k,rows in panels.items()}
        for style in ('actor','recipient','similar'):
            subset = [(r,b,a) for r,b,a in zip(panels['holdout'],base['holdout'],
                      after['holdout'],strict=True) if r['style']==style]
            require(len(subset)==1536,'holdout stratum')
            scores['holdout_'+style] = compare(*zip(*subset))
        results[arm]=scores
    return dict(runs=runs,replication=equations,symmetry=results,
                budget=dict(reservation='c5a45206d288193689a7cc41661367e9f2ebca43',
                            prototype_encoders=1,ridge_fits=4,examples=4608,
                            additional_fits=0,additional_training_authorized=False),
                optimizer_updates=0,promotion=False,
                limitations=['Synthetic events only. The holdout followed initial fitting.',
                             'Similar actions remain unresolved. No operational qualification.'])


if __name__=='__main__':
    print(json.dumps(close(Path(sys.argv[1])),indent=2))
