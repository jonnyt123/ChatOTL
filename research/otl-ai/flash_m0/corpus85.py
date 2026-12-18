"""Select image-disjoint SNLI training pairs and a separate matched-premise diagnostic."""
from collections import Counter
from pathlib import Path
import random
import sys
import corpus84 as old
from corpus84 import c,require,overlap,eligible,identities

PARENT = '604a2286d9d5fe47ec1d7c90e517ed54791d2ac1447df13fa8e653333e34eaf0'
LOW,HIGH,TRIPLES = 12000,4800,300


def select(stream,blocked,groups,limits=(LOW,HIGH,TRIPLES)):
    # Reserve complete premise groups first. Never reuse a held-out image or sentence
    # across groups. Within each triplet the premise is deliberately shared.
    pools = [[],[],[]]
    pending = {}
    used,images = set(blocked),set(groups)
    for r in stream:
        require(r['source']=='snli' and r['split']=='train','source')
        g = c.groupkey(r)
        if not g or g in images or not eligible(r) or c.keys(r)&used:
            continue
        if len(pools[2])<3*limits[2]:
            key = (g,r['a'])
            group = pending.setdefault(key,{})
            group.setdefault(r['label'],r)
            if len(group)!=3:
                continue
            rows = [group[i] for i in range(3)]
            keys = set.union(*(c.keys(z) for z in rows))
            if len(keys)!=4 or keys&used:
                continue
            pools[2].extend(rows)
            if len(pools[2])==3*limits[2]:
                pending.clear()
        else:
            slot = int(overlap(r))
            if len(pools[slot])>=limits[slot]:
                continue
            keys = c.keys(r)
            if len(keys)!=2:
                continue
            pools[slot].append(r)
        used.update(keys)
        if len(pools[0])+len(pools[1])==0:
            images.add(g)
        if [len(q) for q in pools]==[limits[0],limits[1],3*limits[2]]:
            break
    require(list(map(len,pools))==[limits[0],limits[1],3*limits[2]],f'pool size {list(map(len,pools))}')
    return pools


def load(root,cache):
    previous,synthetic,panels,parent = old.load(root,cache)
    require(c.digest(c.canonical(parent))==PARENT,'F84 panel drift')
    path = Path(cache)/'snli.zip'
    import json
    trace = json.loads((Path(root)/'context_control_a/trace.json').read_bytes())
    ids = {i for batch in trace for src,i,_ in batch if src=='snli'}
    blocked,groups = c.quarantine(r for r in c.snli_rows(path,'train') if r['index'] in ids)
    for split in ('validation','test'):
        s,g = c.quarantine(c.snli_rows(path,split))
        blocked.update(s)
        groups.update(g)
    for r in synthetic+panels['action']+panels['challenge']:
        blocked.update(c.keys(r))
    low,high,matched = select(c.snli_rows(path,'train'),blocked,groups)
    require(min(Counter(r['label'] for r in high).get(i,0) for i in range(3))>=100,'coverage')
    fit_images = {c.groupkey(r) for r in low+high}
    hold_images = {c.groupkey(r) for r in matched}
    require(len(hold_images)==TRIPLES and fit_images.isdisjoint(hold_images),'image collision')
    panels['matched'] = matched
    info = dict(training_images=len(fit_images),parent=PARENT,source=parent['source'],synthetic=parent['synthetic'],
                evaluation=parent['panels'],selection='SNLI train in archive order, held-out triplets first')
    for k,rows in [('low',low),('high',high),('matched',matched)]:
        info[k] = dict(n=len(rows),labels=dict(Counter(r['label'] for r in rows)),digest=identities(rows))
    return low+high,synthetic,panels,info


def schedule(seed):
    rng = random.Random({'a':85031,'b':85067}[seed])
    pools = [list(range(LOW)),list(range(LOW,LOW+HIGH)),list(range(LOW+HIGH,LOW+HIGH+5120))]
    for pool in pools:
        rng.shuffle(pool)
    return [pools[0][10*i:10*i+10]+pools[1][4*i:4*i+4]+pools[2][2*i:2*i+2] for i in range(1200)]


if __name__=='__main__':
    _,_,_,info = load(*sys.argv[1:3])
    print('F85_PREFLIGHT',info['low'],info['high'],info['matched'],flush=True)
    (Path(sys.argv[3])/'manifest.json').write_bytes(c.canonical(info))
