"""Bounded F91 rehearsal and independently authored role groups."""
import hashlib
import random
import json
from panel91 import groups, rows
from panel90 import build as f90

STEPS, REPLAY, BATCH = 600, 8, 16
SEEDS = {'a': 91031, 'b': 91067}
MODES = ('ce', 'contrast')
PARENT_MANIFEST = 'd8a827933da8aef17aa1c2b43302dd8871614830731f57d76fecbb3f45a0c2c4'
POSITIONS = len(SEEDS)*len(MODES)*(STEPS+REPLAY)*4096


def hash_rows(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),
                      ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def plan(seed):
    rng = random.Random(SEEDS[seed])
    pools = [list(range(n)) for n in (len(groups('fit')),1200,12000,4800)]
    for p in pools:
        rng.shuffle(p)
    role,triplet,ordinary,high = pools
    return [dict(role=role[i],natural=list(range(16800+3*triplet[i],16803+3*triplet[i]))
                 +ordinary[i*5:i*5+5]+[12000+j for j in high[i*2:i*2+2]])
            for i in range(STEPS)]


def sentences(data):
    return {s.lower().strip() for r in data for k in ('a','b')
            for s in [r[k],*r[k].rstrip('.').split('. ')]}


def preflight(root,cache):
    from corpus86 import load, c, require
    train,aux,panels,manifest = load(root,cache)
    require(hash_rows(manifest)==PARENT_MANIFEST,'history manifest')
    fit,test = rows('fit'),rows('test')
    seen = sentences(train+aux+[r for panel in panels.values() for r in panel]+f90())
    fs,ts = sentences(fit),sentences(test)
    require(not (fs&seen or ts&seen or fs&ts),'sentence reuse')
    require(len(train)==20400,'natural corpus')
    for seed in SEEDS:
        batches = plan(seed)
        require(len({b['role'] for b in batches})==STEPS,'role reuse')
        require(all(len(set(b['natural']))==10 for b in batches),'rehearsal')
    return train,panels,dict(parent=PARENT_MANIFEST,fit=hash_rows(fit),test=hash_rows(test),
        plans={s:hash_rows(plan(s)) for s in SEEDS},primary=2400,replay=32,
        positions=POSITIONS,cpu_cap_seconds=3600)
