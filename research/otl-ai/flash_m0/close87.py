"""Independent offline reconciliation of F87. No PyTorch or pickle execution."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from close86 import check_states
from close84 import hashes,check_weights
from retention87 import check
from compare87 import compare
from corpus67 import canonical, require

LOCK = 'b91e3e946a09ff1f6caa4c9a8cee1b54eec79aef'
SOURCE = '7e72f3d4a040ea4c3b70d126f7caa518b23c79c8'
MANIFEST = 'd8a827933da8aef17aa1c2b43302dd8871614830731f57d76fecbb3f45a0c2c4'


def historical(panels,path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()=='e7e747f8285e8ffa220d623f3120d24239844200ede8c1b2165dfef614491edb','parent audit')
    count = 0
    for name,old in json.loads(raw)['panels'].items():
        new = panels[name]
        require(all(new[k]==old[k] for k in ('labels','high')),'evaluation identity')
        for seed in 'ab':
            for before,after in [('balanced','parent'),('frozen','frozen')]:
                pred = old['seeds'][seed]['scores'][before]['pred']
                require(pred==new['seeds'][seed]['scores'][after]['pred'],'historical predictions')
                count += len(pred)
    return count


def training(folder):
    h = hashes(folder)
    require(len(h)==20 and h['manifest.json']==MANIFEST,'coverage')
    require((folder/'reservation.txt').read_text().strip()==LOCK and
            (folder/'source.txt').read_text().strip()==SOURCE,'identity')
    cpu = 0.
    for seed,number in [('a',87031),('b',87067)]:
        rng = random.Random(number)
        pools = [list(range(lo,hi)) for lo,hi in [(0,1200),(0,12000),(12000,16800),(20400,25520)]]
        for pool in pools:
            rng.shuffle(pool)
        streams = [iter(q) for q in pools[1:]]
        stream = [[16800+3*group+i for i in range(3)] +
                  [next(streams[j]) for j in [0]*7+[1]*4+[2]*2] for group in pools[0]]
        require(len({i for batch in stream for i in batch})==19200,'repeat exposure')
        for mode in ('mild','guarded'):
            arm = folder/(seed+'_'+mode)
            check_weights(arm)
            check_states(arm)
            record = json.loads((arm/'ledger.json').read_bytes())
            require(record['scope']==dict(manifest=MANIFEST,seed=seed,mode=mode,source=SOURCE,
                    reservation=LOCK,plan=hashlib.sha256(canonical(stream)).hexdigest()),'schedule')
            require((record['primary'],record['replay'],record['positions'])==(1200,8,4947968)
                    and record['recovery'] is True and record['promotion'] is False,'ledger')
            loss = record['losses']
            require(len(loss)==1208 and all(math.isfinite(x) for x in loss)
                    and loss[-16:-8]==loss[-8:],'recovery')
            cpu += record['cpu']
    require(0<cpu<3600,'CPU')
    return h,cpu


def close(root):
    h,cpu = training(root/'training-output')
    audit = root/'audit-output'
    files = hashes(audit)
    data = json.loads((audit/'results.json').read_bytes())
    require(h==data['training_hashes'] and data['source']==SOURCE and data['reservation']==LOCK,'audit binding')
    require(data['arm_cpu_seconds']==cpu and data['training_updates']==4832 and
            data['positions']==19791872 and data['audit_updates']==0 and data['promotion'] is False,'budget')
    require(set(files)=={'cpu.txt','source.txt','paired.json','results.json'},'audit inventory')
    count = historical(data['panels'],root.parent/'foundation86/audit-output/results.json')
    results = compare(data['panels'])
    require(results==json.loads((audit/'paired.json').read_bytes()),'paired reconciliation')
    return dict(reservation=LOCK,source=SOURCE,training_hashes=h,audit_hashes=files,
                budget=dict(primary=4800,replay=32,positions=19791872,arm_cpu_seconds=cpu,
                            additional_training_authorized=False,available_positions=0),
                historical_predictions=count,retention=check(results),
                comparison=results,promotion=False)


if __name__=='__main__':
    print(json.dumps(close(Path(sys.argv[1])),indent=2,allow_nan=False))
