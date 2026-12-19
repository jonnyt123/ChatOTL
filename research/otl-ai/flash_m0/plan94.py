"""Bounded error-mined rehearsal using only historical fitting examples."""
import random
from plan93 import preflight as prior, hash_rows, clauses, groups, POSITIONS, STEPS, REPLAY, BATCH
SEEDS={'a':94031,'b':94067}
MODES=('control','context')
PARENT='4c5b9fe7dbcb2f7c048b263d0c64ae1b9c2d216135352ea470e21ca7e880dd91'


def risk(y,a,b):
    return 0 if b==y else (2 if a==y else 1)


def mining_summary(natural,old,recent):
    result={}
    for name,start,end in [('high',12000,16800),('matched',16800,20400)]:
        result[name]={}
        for y in range(3):
            ids=[i for i in range(start,end) if natural[i]['label']==y]
            a=[old[i-12000]==y for i in ids];b=[recent[i-12000]==y for i in ids]
            result[name][str(y)]=dict(n=len(ids),retained=sum(x and z for x,z in zip(a,b)),
                lost=sum(x and not z for x,z in zip(a,b)),recovered=sum(not x and z for x,z in zip(a,b)),
                both_wrong=sum(not x and not z for x,z in zip(a,b)))
    return result


def plan(seed,natural,mined):
    rng=random.Random(SEEDS[seed])
    a,b=[list(map(int,mined[k])) for k in ('old','recent')]
    if len(a)!=8400 or len(b)!=8400:raise ValueError('mining coverage')
    def score(i):return risk(natural[i]['label'],a[i-12000],b[i-12000])
    roles=list(range(len(groups('fit'))));triplets=list(range(1200));ordinary=list(range(12000))
    high=[[i for i in range(12000,16800) if natural[i]['label']==y] for y in range(3)]
    if len(high[0])<STEPS*3 or min(map(len,high[1:]))<100:raise ValueError('high inventory')
    for p in [roles,triplets,ordinary,*high]:rng.shuffle(p)
    triplets.sort(key=lambda j:sum(score(i) for i in range(16800+3*j,16803+3*j)),reverse=True)
    for p in high:p.sort(key=score,reverse=True)
    # Mine one difficult entailment and retain two further diverse entailments.
    hard=high[0][:STEPS];extra=high[0][STEPS:]
    rng.shuffle(extra)
    return [dict(role=roles[i],natural=list(range(16800+3*triplets[i],16803+3*triplets[i]))
                 +ordinary[i*2:i*2+2]+[hard[i]]+extra[i*2:i*2+2]
                 +[p[i%len(p)] for p in high[1:]]) for i in range(STEPS)]


def preflight(root,cache,mining):
    from corpus86 import overlap,require
    natural,panels,info=prior(root,cache)
    require(hash_rows(info)==PARENT,'F93 manifest')
    require(set(mining)==set(SEEDS),'mining seeds')
    plans={}
    for s,z in mining.items():
        require(set(z)=={'old','recent','summary'},'mining fields')
        a,b=[list(map(int,z[k])) for k in ('old','recent')]
        require(len(a)==len(b)==8400 and set(a+b)<={0,1,2},'mining predictions')
        require(mining_summary(natural,a,b)==z['summary'],'mining summary')
        p=plan(s,natural,z)
        require(len({b['role'] for b in p})==STEPS,'role groups')
        for batch in p:
            ids=batch['natural']
            require(len(set(ids))==10 and [natural[j]['label'] for j in ids[-5:]]==[0,0,0,1,2]
                    and all(overlap(natural[j]) for j in ids[-5:]),'high labels')
        plans[s]=p
    return natural,panels,dict(parent=PARENT,fit=info['fit'],clauses=info['clauses'],
        mining=hash_rows(mining),plans={s:hash_rows(p) for s,p in plans.items()},primary=2400,replay=32,positions=POSITIONS,
        high_exposures=[1800,600,600],high_unique={s:[len({j for b in p for j in b['natural'][-5:] if natural[j]['label']==y}) for y in range(3)] for s,p in plans.items()},
        cpu_cap_seconds=3600)
