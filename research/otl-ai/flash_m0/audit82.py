"""Read-only independent label and output audit for F82."""
import json
import hashlib
import sys
from pathlib import Path
import panel82 as p
import audit81
from audit81 import require

PEOPLE = set(' '.join(p.TRAIN+p.TEST+p.old.PEOPLE+p.prev.DEV).split())
VERBS = {v:k for k,pair in enumerate(p.ACTIONS+p.NEW+p.old.VERBS+p.prev.TEST_VERBS)
         for v in pair.split()}


def parse(text):
    tokens = text.lower().rstrip('.').split()
    nouns = [w for w in tokens if w in PEOPLE]
    verb, = [VERBS[t] for t in tokens if t in VERBS]
    if 'by' in tokens:
        nouns.reverse()
    require(len(nouns)==2 and nouns[0]!=nouns[1],'roles')
    return (*nouns,verb),'not' in tokens


def validate(rows):
    for r in rows:
        edges = [parse(s) for s in r['a'][:-1].split('. ')]
        facts = dict(edges)
        key,negative = parse(r['b'])
        require(len(edges)==len(facts),'duplicate fact')
        expected = 1 if key not in facts else 2*int(facts[key]!=negative)
        require(r['label']==expected,'rendered label')


def run(path):
    raw = path.read_bytes()
    d = json.loads(raw)
    train,_ = p.fit()
    panels = p.panels()
    p.check(train,panels)
    validate(train)
    require(d['train']==p.old.digest(train) and d['optimizer_updates']==0
            and d['promotion'] is False,'scope')
    preds = d['predictions']
    require(set(preds)=={'without_action','role','flash_a','flash_b'},'arms')
    results = {}
    for name,rows in panels.items():
        validate(rows)
        require(d['panels'][name]==p.old.digest(rows),'panel identity')
        results[name]={}
        for arm,values in preds.items():
            require(values.keys()==panels.keys(),'panel coverage')
            y = values[name]
            report = audit81.stats(rows,y)
            require(report['flips']==0,'order sensitivity')
            if name=='fresh':
                report['styles']={}
                for style in ('action','binding','fronted'):
                    part = [(r,v) for r,v in zip(rows,y,strict=True) if r['style']==style]
                    report['styles'][style]=p.prev.metrics(*zip(*part))
            results[name][arm] = report
    return dict(results=results,results_sha256=hashlib.sha256(raw).hexdigest(),
                optimizer_updates=0,promotion=False)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
