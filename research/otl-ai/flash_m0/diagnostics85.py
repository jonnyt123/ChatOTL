"""Separate corrections of false entailment from neutral/contradiction swaps."""
import json
from pathlib import Path
import sys
from corpus67 import require
from compare85 import compare


def transitions(y,mask,base,pred):
    rows = {label:dict(fixed_from_entail=0,lost_to_entail=0,fixed_swap=0,lost_swap=0)
            for label in '12'}
    for label,use,a,b in zip(y,mask,base,pred,strict=True):
        if use!='1' or label=='0' or (a==label)==(b==label):
            continue
        if b==label:
            key = 'fixed_from_entail' if a=='0' else 'fixed_swap'
        else:
            key = 'lost_to_entail' if b=='0' else 'lost_swap'
        rows[label][key] += 1
    return {'neutral':rows['1'],'contradiction':rows['2']}


def analyze(panels):
    verified = compare(panels)
    out = {}
    for name in ('validation','test'):
        p = panels[name]
        for base in ('parent','control'):
            pair = {}
            changes = []
            for seed,z in p['seeds'].items():
                a,b = [z['scores'][m]['pred'] for m in (base,'contrast')]
                rows = transitions(p['labels'],p['high'],a,b)
                delta = [int(v==y)-int(u==y) for y,h,u,v in zip(p['labels'],p['high'],a,b,strict=True)
                         if h=='1' and y!='0']
                ref = verified[name+'_hard'][seed]['contrast_vs'][base]
                for key,value in [('fixed',1),('lost',-1)]:
                    require(sum(n for r in rows.values() for k,n in r.items() if k.startswith(key))
                            ==delta.count(value)==ref[key],'transition reconciliation')
                pair[seed] = rows
                changes.append(delta)
            pair['both_fixed'] = sum(x==y==1 for x,y in zip(*changes,strict=True))
            pair['both_lost'] = sum(x==y==-1 for x,y in zip(*changes,strict=True))
            out[name+'_vs_'+base] = pair
    return out


if __name__=='__main__':
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_bytes())['panels']),indent=2))
