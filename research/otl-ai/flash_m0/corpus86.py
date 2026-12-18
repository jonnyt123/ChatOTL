"""New matched SNLI premises with F85 rehearsal and identical evaluation panels."""
import json
import random
import sys
from pathlib import Path
from corpus85 import c,require,overlap,select,identities,load as previous

PARENT = '5bc6fb43325b363590603e5f5f59ea0022824e00e4b527a3fc70dcc1a7107ad2'
SEEDS = {'a':86031,'b':86067}


def load(root,cache):
    old,synthetic,panels,manifest = previous(root,cache)
    require(c.digest(c.canonical(manifest))==PARENT,'parent')
    path = Path(cache)/'snli.zip'
    trace = json.loads((Path(root)/'context_control_a/trace.json').read_bytes())
    ids = {i for batch in trace for src,i,_ in batch if src=='snli'}
    blocked,groups = c.quarantine(r for r in c.snli_rows(path,'train') if r['index'] in ids)
    for rows in (panels['matched'],c.snli_rows(path,'validation'),c.snli_rows(path,'test')):
        keys,images = c.quarantine(rows)
        blocked.update(keys)
        groups.update(images)
    for r in old+synthetic+panels['action']+panels['challenge']:
        blocked.update(c.keys(r))
    _,_,fresh = select(c.snli_rows(path,'train'),blocked,groups,(0,0,1200))
    keys,images = c.quarantine(fresh)
    require(len(images)==1200 and len(keys)==4800 and not (keys&blocked or images&groups),'isolation')
    info = dict(parent=PARENT,triplets=1200,digest=identities(fresh),
                high_by_label=[sum(overlap(r) for r in fresh[i::3]) for i in range(3)],
                rehearsal=manifest['high'],source=manifest['source'])
    return old+fresh,synthetic,panels,info


def schedule(seed):
    rng = random.Random(SEEDS[seed])
    pools = [list(range(1200)),list(range(12000)),list(range(12000,16800)),list(range(20400,25520))]
    for pool in pools:
        rng.shuffle(pool)
    groups,low,high,aux = pools
    return [list(range(16800+3*g,16803+3*g))+low[i*7:i*7+7]+high[i*4:i*4+4]+aux[i*2:i*2+2]
            for i,g in enumerate(groups)]


if __name__=='__main__':
    _,_,_,info = load(*sys.argv[1:3])
    print('F86_PREFLIGHT',info['digest'],info['high_by_label'])
    (Path(sys.argv[3])/'manifest.json').write_bytes(c.canonical(info))
