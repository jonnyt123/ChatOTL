"""Capped role rehearsal and label-balanced high-overlap natural examples."""
import random
from plan91 import hash_rows, sentences, preflight as prior
from panel91 import groups, FIT_VERBS, rows
from panel92 import build

STEPS, REPLAY, BATCH = 600, 8, 16
SEEDS={'a':92031,'b':92067}
MODES=('rehearse','clause')
CLAUSES=12
POSITIONS=4*(STEPS+REPLAY)*(BATCH+CLAUSES)*256


def clauses(block):
    result=[]
    for r in block:
        query=set(r['b'].lower().rstrip('.').split())
        forms=[set(v.split()) for v in FIT_VERBS if set(v.split())&query]
        if len(forms)!=1:
            raise ValueError('query predicate')
        parts=r['a'].rstrip('.').split('. ')
        related=[bool(forms[0]&set(s.lower().split())) for s in parts]
        if len(parts)!=2 or sum(related)!=1:
            raise ValueError('clause predicate')
        result.extend(dict(a=s+'.',b=r['b'],label=r['label'] if match else 1)
                      for s,match in zip(parts,related,strict=True))
    return result


def plan(seed,natural):
    rng=random.Random(SEEDS[seed])
    roles=list(range(len(groups('fit'))))
    triplets=list(range(1200))
    ordinary=list(range(12000))
    high=[[i for i in range(12000,16800) if natural[i]['label']==y] for y in range(3)]
    for p in [roles,triplets,ordinary,*high]:
        if len(p)<(100 if p in high else STEPS):
            raise ValueError('insufficient label-balanced rehearsal')
        rng.shuffle(p)
    return [dict(role=roles[i],natural=list(range(16800+3*triplets[i],16803+3*triplets[i]))
                 +ordinary[i*4:i*4+4]+[p[i%len(p)] for p in high])
            for i in range(STEPS)]


def preflight(root,cache):
    from corpus86 import overlap, require
    natural,panels,info=prior(root,cache)
    fresh=build()
    require(len(fresh)==2304 and len({(r['a'],r['b']) for r in fresh})==2304,'F92 panel')
    seen=sentences(natural+[r for p in panels.values() for r in p]+rows('fit')+rows('test'))
    from panel90 import build as older
    require(not sentences(fresh)&(seen|sentences(older())),'F92 isolation')
    require(all(overlap(r) for r in natural[12000:16800]),'high rehearsal')
    plans={s:plan(s,natural) for s in SEEDS}
    for p in plans.values():
        require(len({x['role'] for x in p})==STEPS,'role exposure')
        require(all(len(set(x['natural']))==10 and [natural[j]['label'] for j in x['natural'][-3:]]==[0,1,2] for x in p),'balanced schedule')
    return natural,panels,dict(parent=hash_rows(info),fit=info['fit'],test=hash_rows(fresh),
        clauses=hash_rows([r for b in groups('fit') for r in clauses(b)]),
        plans={s:hash_rows(p) for s,p in plans.items()},
        high_unique={s:[len({x['natural'][-3+y] for x in p}) for y in range(3)] for s,p in plans.items()},
        high_exposures_by_label=[STEPS]*3,primary=2400,replay=32,
        positions=POSITIONS,cpu_cap_seconds=3600)
