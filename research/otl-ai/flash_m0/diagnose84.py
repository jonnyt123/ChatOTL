"""Post-hoc class-specific changes and grouping. No fitting or selection."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import sys
from compare84 import compare,require

LABELS = ('entailment','neutral','contradiction')


def errors(y,base,pred,mask):
    # Transitions by true class, with rows = former guess and columns = new guess.
    cubes = [[[0]*3 for _ in range(3)] for _ in range(3)]
    for target,b,a,m in zip(y,base,pred,mask,strict=True):
        require(target in '012' and a in '012' and b in '012' and m in '01','label')
        if m=='1':
            cubes[int(target)][int(b)][int(a)]+=1
    out = {}
    for i,cube in enumerate(cubes):
        n = sum(map(sum,cube))
        require(n>0,'absent class')
        old = sum(cube[i])
        new = sum(r[i] for r in cube)
        out[LABELS[i]] = dict(n=n,before=old,after=new,fixed=new-cube[i][i],
                              lost=old-cube[i][i],transitions=cube)
    return dict(classes=out,balanced_before=sum(r['before']/r['n'] for r in out.values())/3,
                balanced_after=sum(r['after']/r['n'] for r in out.values())/3)


def groups(rows,whole,clauses):
    blocks = defaultdict(list)
    for row,x,y in zip(rows,whole,clauses,strict=True):
        blocks[row['a']].append((int(x)==row['label'],int(y)==row['label']))
    require(all(len(v)==12 for v in blocks.values()),'incomplete premise')
    before = sum(all(x for x,y in v) for v in blocks.values())
    after = sum(all(y for x,y in v) for v in blocks.values())
    return dict(premises=len(blocks),complete_whole=before,complete_clauses=after)


def analyze(records):
    import panel83,challenge83
    checked = compare(records)
    natural = {}
    synthetic = {}
    for k in ('validation','test'):
        r = records[k]
        high = r['high']
        selected = [y for y,m in zip(r['labels'],high,strict=True) if m=='1']
        natural[k] = dict(label_counts=dict(Counter(selected)),always_entail=selected.count('0')/len(selected))
        for seed,arm in r['seeds'].items():
            pred = arm['scores']
            data = errors(r['labels'],pred['frozen']['pred'],pred['transfer']['pred'],high)
            delta = sum(z['fixed']-z['lost'] for z in data['classes'].values())
            require(delta==checked[k+'_high'][seed]['transfer_vs']['frozen']['delta'],'paired change')
            natural[k][seed] = data
    for k,rows in [('action',panel83.fresh()),('challenge',challenge83.build())]:
        raw = records[k]
        pooled = records[k+'_clauses']
        require(raw['labels']==''.join(str(r['label']) for r in rows),'row order')
        synthetic[k] = {}
        for seed in ('a','b'):
            synthetic[k][seed] = {name:groups(rows,z['pred'],pooled['seeds'][seed]['scores'][name]['pred'])
                                   for name,z in raw['seeds'][seed]['scores'].items()}
    return dict(high_overlap=natural,complete_events=synthetic,post_hoc=True,promotion=False)


if __name__=='__main__':
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_bytes())['panels']),indent=2))
