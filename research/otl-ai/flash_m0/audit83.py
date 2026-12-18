"""Read-only F83 audit. No fit, neural runtime or optimizer needed."""
import hashlib
import json
import math
import sys
from pathlib import Path

import action83
import panel83
import close82
from audit81 import require
from panel80 import digest


def validate(data,people,verbs):
    noun_set = set(' '.join(people).split())
    actions = {word:i for i,forms in enumerate(verbs) for word in forms.split()}
    def parse(s):
        tokens = s.lower().rstrip('.').split()
        u,v = (w for w in tokens if w in noun_set)
        verb, = (actions[w] for w in tokens if w in actions)
        if 'by' in tokens:
            u,v = v,u
        return (u,verb,v),'not' in tokens
    for r in data:
        parts = r['a'][:-1].split('. ')
        facts = dict(parse(s) for s in parts)
        key,neg = parse(r['b'])
        require(len(parts)==len(facts) and r['label']==(1 if key not in facts else
                2*int(facts[key]!=neg)),'semantic label')


def verify_fit(encoder,train,state):
    weights = state['weights']
    require(len(weights)==56 and all(map(math.isfinite,weights)) and
            state['regularization']==.25 and state['examples']==2048,'fit shape')
    # Independently accumulate X^T(Xw-y)+lambda*w without solving again.
    terms = [[.25*w] for w in weights]
    for x,y in action83.examples(train,encoder):
        err = math.fsum(a*b for a,b in zip(x,weights,strict=True))-y
        for acc,v in zip(terms,x,strict=True):
            acc.append(v*err)
    residual = max(abs(math.fsum(t)) for t in terms)
    require(len(terms[0])==2049 and residual<1e-8,'coefficient mismatch')
    return residual


def read(path):
    return json.loads(path.read_bytes())


def audit(root):
    folder = root/'foundation83'
    old = root/'foundation82'
    reservation = read(folder/'reservation.json')
    state = read(folder/'action.json')
    encoder = action83.load_encoder(old/'fit-output/encoder.json')
    frozen = read(folder/'frozen-output/results.json')
    previous = read(old/'symmetry-output/results.json')
    require(frozen['optimizer_updates']==frozen['additional_fits']==0 and
            frozen['promotion'] is False,'frozen scope')
    panel83.verify()
    train = panel83.fit()
    validate(train,panel83.TRAIN_PEOPLE,panel83.TRAIN)
    panels = panel83.panels()
    validate(panels['new'],panel83.TEST_PEOPLE,panel83.NEW)
    require(digest(train)==reservation['train'] and
            {k:digest(v) for k,v in panels.items()}==reservation['evaluation']==frozen['panels'],'panel')
    residual = verify_fit(encoder,train,state)
    require(set(frozen['predictions'])=={'role','flash_a','flash_b'},'seeds')
    reports = {}
    for name,rows in panels.items():
        margins = [action83.predict(encoder,state,r['a'],r['b']) for r in rows]
        reports[name] = {}
        for seed,pred in frozen['predictions'].items():
            if name!='new':
                require(pred[name]==previous['predictions'][seed+'_symmetric'][name],'historical replay')
            results = {}
            for mode,threshold in reservation['thresholds'].items():
                y = [action83.apply(v,m,threshold) for v,m in zip(pred[name],margins,strict=True)]
                stats = close82.compare(rows,pred[name],y)
                stats['prediction_sha256'] = digest(y)
                if name in ('new','holdout'):
                    stats['by_style'] = {}
                    for style in sorted({r['style'] for r in rows}):
                        selected = [(r,b,a) for r,b,a in zip(rows,pred[name],y,strict=True)
                                    if r['style']==style]
                        stats['by_style'][style] = close82.compare(*zip(*selected))
                results[mode] = stats
            reports[name][seed] = results
    return dict(residual=residual,panels=reports,promotion=False,optimizer_updates=0,
                historical_replayed=75264,additional_fits=0,
                frozen_sha256=hashlib.sha256((folder/'frozen-output/results.json').read_bytes()).hexdigest())


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
