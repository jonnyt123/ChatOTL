"""Independent rendered-label, order-pair and retained-prediction checks."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import panel81 as p

VERBS = {v:k for k,forms in enumerate(p.TRAIN_VERBS+p.TEST_VERBS+p.panel80.VERBS)
         for v in forms.split()}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def fact(text):
    words = text.lower().replace('the young ','the ').strip('.').split()
    a,b = words[1],words[-1]
    verb, = [VERBS[t] for t in words if t in VERBS]
    if 'by' in words:
        a,b = b,a
    return (a,verb,b),'not' in words


def validate(rows):
    for row in rows:
        facts = dict(fact(s) for s in row['a'][:-1].split('. '))
        key,neg = fact(row['b'])
        label = 1 if key not in facts else 2 if facts[key]!=neg else 0
        require(label==row['label'],'label')


def stats(rows,values):
    report = p.metrics(rows,values)
    pairs = defaultdict(list)
    groups = defaultdict(list)
    for r,y in zip(rows,values,strict=True):
        pairs[tuple(sorted(r['a'][:-1].split('. '))),r['b']].append(y)
        groups[r['a']].append(r['label']==y)
    require(all(len(v)==2 for v in pairs.values()),'order pairs')
    report['flips'] = sum(a!=b for a,b in pairs.values())
    report['groups'] = len(groups)
    report['perfect'] = sum(all(v) for v in groups.values())
    return report


def audit(folder,legacy):
    raw = (folder/'results.json').read_bytes()
    data = json.loads(raw)
    old = json.loads(legacy.read_bytes())
    require(data['optimizer_updates']==0 and data['closed_form_fits']==4 and data['failed_prior_fits']==1 and
            data['promotion'] is False and data['weights']==old['weights'],'scope')
    panels = dict(fresh=p.fresh(),legacy=p.panel80.build())
    train = p.fit()
    p.verify(train,*panels.values())
    validate(train)
    require(data['fit_digest']==p.panel80.digest(train) and data['fit_count']==4096,'fit')
    outputs = data['predictions']
    require(set(outputs)=={'alignment_knn'}|{k+'_'+s for k in ('whole','hidden','clause','combined') for s in 'ab'},'arms')
    report = {}
    for tag,rows in panels.items():
        validate(rows)
        require(p.panel80.digest(rows)==data['panel_hashes'][tag],'identity')
        if tag=='legacy':
            for seed in 'ab':
                require(outputs['whole_'+seed][tag]==old['models'][seed]['predictions']['whole'],'baseline drift')
        report[tag]={}
        for k,pred in outputs.items():
            v = stats(rows,pred[tag])
            require(k.startswith('whole') or v['flips']==0,'permutation drift')
            if tag=='fresh':
                v['by_style']={s:sum(y==r['label'] for y,r in zip(pred[tag],rows,strict=True)
                    if r['style']==s) for s in ('chain','reciprocal','past')}
            report[tag][k]=v
    return dict(results=report,sha256=hashlib.sha256(raw).hexdigest(),optimizer_updates=0,
                closed_form_fits=4,failed_prior_fits=1,additional_fits=0,promotion=False)


if __name__=='__main__':
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
