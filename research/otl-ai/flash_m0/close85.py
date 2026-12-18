"""Independent offline reconciliation of F85. No PyTorch or pickle execution."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from close84 import hashes,check_weights
from compare85 import compare
from corpus67 import canonical, require

LOCK = '839d9a60e53f1af3361c4abbe4b137ab981f57ac'
SOURCE = '76941a0164d3c0ca744a49470399a6bf3a01984b'
MANIFEST = '5bc6fb43325b363590603e5f5f59ea0022824e00e4b527a3fc70dcc1a7107ad2'


def historical(panels,path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()=='5d6571b6d24ddb692a29691d9d8ccd7d6c83adcc4398f4f99584fd65aefb34f1','parent audit')
    count = 0
    for name,old in json.loads(raw)['panels'].items():
        new = panels[name]
        require(all(new[k]==old[k] for k in ('labels','high')),'evaluation identity')
        for seed in 'ab':
            for before,after in [('transfer','parent'),('frozen','frozen')]:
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
    for seed,number in [('a',85031),('b',85067)]:
        rng = random.Random(number)
        pools = [list(range(lo,hi)) for lo,hi in [(0,12000),(12000,16800),(16800,21920)]]
        for pool in pools:
            rng.shuffle(pool)
        streams = [iter(q) for q in pools]
        stream = [[next(streams[j]) for j in [0]*10+[1]*4+[2]*2] for _ in range(1200)]
        require(len({i for batch in stream for i in batch})==19200,'repeat exposure')
        for mode in ('control','contrast'):
            arm = folder/(seed+'_'+mode)
            check_weights(arm)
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
    count = historical(data['panels'],root.parent/'foundation84/audit-output/results.json')
    results = compare(data['panels'])
    require(results==json.loads((audit/'paired.json').read_bytes()),'paired reconciliation')
    return dict(reservation=LOCK,source=SOURCE,training_hashes=h,audit_hashes=files,
                budget=dict(primary=4800,replay=32,positions=19791872,arm_cpu_seconds=cpu,
                            additional_training_authorized=False,available_positions=0),
                historical_predictions=count,comparison=results,promotion=False)


if __name__=='__main__':
    print(json.dumps(close(Path(sys.argv[1])),indent=2,allow_nan=False))
