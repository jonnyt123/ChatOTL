"""Matched F93 rehearsal with additional unique high-overlap entailments."""
import random
from plan92 import preflight as prior, clauses, hash_rows, groups, POSITIONS, STEPS, REPLAY, BATCH
SEEDS={'a':93031,'b':93067}
MODES=('control','conditional')
PARENT='589449ce73f951af45301b1d1555d4904deb0fad92e04f753fb30ced99cc812a'


def plan(seed,natural):
    rng=random.Random(SEEDS[seed])
    roles=list(range(len(groups('fit'))))
    triplets=list(range(1200))
    ordinary=list(range(12000))
    high=[[i for i in range(12000,16800) if natural[i]['label']==y] for y in range(3)]
    if len(high[0])<STEPS*3 or min(map(len,high[1:]))<100:
        raise ValueError('high-overlap inventory')
    for p in [roles,triplets,ordinary,*high]:
        rng.shuffle(p)
    return [dict(role=roles[i],natural=list(range(16800+3*triplets[i],16803+3*triplets[i]))
                 +ordinary[i*2:i*2+2]+high[0][i*3:i*3+3]
                 +[p[i%len(p)] for p in high[1:]]) for i in range(STEPS)]


def preflight(root,cache):
    from corpus86 import overlap,require
    natural,panels,info=prior(root,cache)
    require(hash_rows(info)==PARENT,'F92 manifest')
    plans={s:plan(s,natural) for s in SEEDS}
    for p in plans.values():
        require(len({b['role'] for b in p})==STEPS,'role groups')
        for b in p:
            ids=b['natural']
            require(len(set(ids))==10 and [natural[j]['label'] for j in ids[-5:]]==[0,0,0,1,2]
                    and all(overlap(natural[j]) for j in ids[-5:]),'high labels')
    return natural,panels,dict(parent=PARENT,fit=info['fit'],test=info['test'],clauses=info['clauses'],
        plans={s:hash_rows(p) for s,p in plans.items()},primary=2400,replay=32,positions=POSITIONS,
        high_exposures=[1800,600,600],high_unique={s:[len({j for b in p for j in b['natural'][-5:] if natural[j]['label']==y}) for y in range(3)] for s,p in plans.items()},
        cpu_cap_seconds=3600)
