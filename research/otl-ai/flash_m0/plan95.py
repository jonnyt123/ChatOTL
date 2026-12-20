"""Label-balanced rehearsal across matched, ordinary, overlap and role sources."""
import random
from pathlib import Path
import json
import hashlib
from plan93 import preflight as prior, hash_rows, clauses, groups, POSITIONS, STEPS, REPLAY, BATCH

SEEDS={'a':95031,'b':95067}
MODES=('control','discriminate')
PARENT='4c5b9fe7dbcb2f7c048b263d0c64ae1b9c2d216135352ea470e21ca7e880dd91'
F94_IDS='7e99d277896451fbdee9ea93e43e1f5ba482486436b63889dcc6e19b78c2bf65'


def plan(seed,natural):
    rng=random.Random(SEEDS[seed])
    roles=list(range(len(groups('fit'))))
    triplets=list(range(1200))
    ordinary=[[i for i in range(12000) if natural[i]['label']==y] for y in range(3)]
    high=[[i for i in range(12000,16800) if natural[i]['label']==y] for y in range(3)]
    for p in [roles,triplets,*ordinary,*high]:rng.shuffle(p)
    if min(map(len,ordinary))<400 or len(high[0])<STEPS or min(map(len,high[1:]))<2:
        raise ValueError('rehearsal inventory')
    slots=[0,0,0]
    batches=[]
    for i in range(STEPS):
        pair=[]
        for y in (i%3,(i+1)%3):
            pair.append(ordinary[y][slots[y]])
            slots[y]+=1
        chosen=[high[0][i]]
        for p in high[1:]:
            chosen.extend([p[(2*i)%len(p)],p[(2*i+1)%len(p)]])
        batches.append(dict(role=roles[i],natural=list(range(16800+3*triplets[i],16803+3*triplets[i]))+pair+chosen))
    return batches


def exclude(natural,fit,held,c):
    sentences={s for r in held for s in r['sentence_sha256']}
    images={r['group'] for r in held}
    indices={r['index'] for r in held}
    if (len(held),len(sentences),len(images),len(indices))!=(1800,2400,600,1800):
        raise ValueError('F94 inventory')
    for r in natural:
        if r['index'] in indices or r['group'] in images or c.keys(r)&sentences:
            raise ValueError('F94 natural leakage')
    for r in fit:
        if c.keys(r)&sentences:
            raise ValueError('F94 synthetic or clause leakage')


def preflight(root,cache,held_path):
    from corpus86 import c,overlap,require
    raw=Path(held_path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==F94_IDS,'F94 identity hash')
    natural,panels,info=prior(root,cache)
    require(hash_rows(info)==PARENT,'F93 manifest')
    fit=groups('fit')
    exclude(natural,[r for b in fit for r in b+clauses(b)],json.loads(raw),c)
    plans={s:plan(s,natural) for s in SEEDS}
    for p in plans.values():
        require(len({b['role'] for b in p})==STEPS,'role groups')
        for b in p:
            ids=b['natural']
            require(len(set(ids))==10 and [natural[j]['label'] for j in ids[-5:]]==[0,1,1,2,2]
                    and all(overlap(natural[j]) for j in ids[-5:]),'high labels')
    return natural,panels,dict(parent=PARENT,fit=info['fit'],clauses=info['clauses'],
        excluded_f94=F94_IDS,excluded_rows=1800,excluded_images=600,excluded_sentences=2400,
        plans={s:hash_rows(p) for s,p in plans.items()},primary=2400,replay=32,positions=POSITIONS,
        primary_source_exposures_per_arm=dict(role=3600,matched=1800,ordinary=1200,high=3000,clauses=7200),
        high_exposures=[600,1200,1200],high_unique={s:[len({j for b in p for j in b['natural'][-5:] if natural[j]['label']==y}) for y in range(3)] for s,p in plans.items()},
        cpu_cap_seconds=3600)
