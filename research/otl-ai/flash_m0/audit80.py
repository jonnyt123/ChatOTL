"""Reconstruct labels from rendered sentences and audit retained predictions."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from panel80 import build, digest, VERBS


def check(ok, why):
    if not ok:
        raise ValueError(why)


def parse(text):
    tokens = text.lower().rstrip('.').split()
    positive = 'not' not in tokens
    if 'being' in tokens:
        lookup = {v.split()[1]:v.split()[0] for v in VERBS}
        verb = lookup[tokens[tokens.index('by')-1]]
        return (tokens[-1],verb,tokens[1]),positive
    return (tokens[1],tokens[-3],tokens[-1]),positive


def truth(row):
    facts = dict(parse(s) for s in row['a'][:-1].split('. '))
    check(len(facts)==2 and set(facts.values())=={True,False},'premise')
    edge, positive = parse(row['b'])
    if edge not in facts:
        return 1
    return 0 if facts[edge] == positive else 2


def audit(rows, pred, expected):
    check(len(pred)==len(rows) and all(type(y) is int and y in (0,1,2) for y in pred),'length or label')
    table = Counter()
    complete = Counter()
    by_order = defaultdict(set)
    voice = Counter()
    for row,y in zip(rows,pred,strict=True):
        actual = truth(row)
        check(actual == row['label'],'semantic label')
        table[actual,y] += 1
        complete[row['a'],row['voice']] += int(y==actual)
        by_order[frozenset(row['a'][:-1].split('. ')),row['b']].add(y)
        voice[row['voice']] += int(y==actual)
    matrix = [[table[i,j] for j in range(3)] for i in range(3)]
    balanced = (2*table[0,0]+table[1,1]+2*table[2,2])/12288
    check(matrix==expected['confusion'] and sum(voice.values())==expected['correct']
          and abs(balanced-expected['balanced_accuracy'])<1e-12,'scoring')
    check(len(by_order)==expected['order_pairs']==4096 and
          sum(len(x)>1 for x in by_order.values())==expected['order_flips'],'order')
    check(len(complete)==expected['groups']==1024 and
          sum(n==8 for n in complete.values())==expected['complete_groups'],'joint')
    return dict(expected,correct_by_voice=dict(voice))


def run(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = build()
    check(data['panel']==digest(rows) and data['optimizer_updates']==0 and data['promotion'] is False,'scope')
    check(set(data['models'])=={'a','b'},'seeds')
    results = {}
    for seed,model in data['models'].items():
        check(0<=model['max_delta']<=2e-5 and model['parity_samples']>0,'precision')
        pred = model['predictions']
        check(set(pred)==set(model['metrics'])=={'whole','order_mean','strongest_clause'},'variants')
        results[seed] = {}
        for k,values in pred.items():
            stats = audit(rows,values,model['metrics'][k])
            if k != 'whole':
                check(stats['order_flips']==0,'order invariance')
            stats['gains'] = sum(a!=r['label']==b for a,b,r in zip(pred['whole'],values,rows,strict=True))
            stats['losses'] = sum(a==r['label']!=b for a,b,r in zip(pred['whole'],values,rows,strict=True))
            results[seed][k] = stats
    return dict(results_sha256=hashlib.sha256(raw).hexdigest(),panel=data['panel'],results=results,
                optimizer_updates=0, promotion=False)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
