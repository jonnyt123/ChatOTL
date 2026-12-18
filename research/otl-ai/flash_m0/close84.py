"""Independent offline reconciliation of F84. No PyTorch or pickle execution."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from zipfile import ZipFile
from compare84 import compare
from corpus67 import canonical, require

LOCK = '5b99801bab896242c970bf02bae67b972a7fd855'
SOURCE = '965139d5abd6f0f74c68d137487baa826cd9e046'
MANIFEST = '604a2286d9d5fe47ec1d7c90e517ed54791d2ac1447df13fa8e653333e34eaf0'


def hashes(folder):
    out = {}
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split('  ',1)
        require(name not in out and '..' not in Path(name).parts and not Path(name).is_absolute(),'path')
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,'hash '+name)
        out[name] = digest
    return out


def check_weights(folder):
    raw = (folder/'weights.safetensors').read_bytes()
    start = 8+int.from_bytes(raw[:8],'little')
    header = json.loads(raw[8:start])
    require(len(header)==13 and len(raw)-start==19364*4,'parameter count')
    with ZipFile(folder/'final.pt') as archive:
        buffers = [archive.read('final/data/'+str(i)) for i in range(13)]
    offset = 0
    for entry in sorted(header.values(),key=lambda z:z['data_offsets'][0]):
        a,b = entry['data_offsets']
        require(entry['dtype']=='F32' and a==offset and b-a==math.prod(entry['shape'])*4,'format')
        block = raw[start+a:start+b]
        require(block in buffers,'weight mismatch')
        buffers.remove(block)
        offset = b
    require(not buffers and start+offset==len(raw),'storage')


def training(folder):
    h = hashes(folder)
    require(len(h)==20 and h['manifest.json']==MANIFEST,'coverage')
    require((folder/'reservation.txt').read_text().strip()==LOCK and
            (folder/'source.txt').read_text().strip()==SOURCE,'identity')
    cpu = 0.
    for seed,number in [('a',84031),('b',84067)]:
        streams = {'natural':[],'transfer':[]}
        rng = random.Random(number)
        for _ in range(1200):
            base = rng.sample(range(17484),16)
            streams['natural'].append(base)
            streams['transfer'].append(base[:8]+[17484+i for i in rng.sample(range(5120),8)])
        for mode,stream in streams.items():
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
    results = compare(data['panels'])
    require(results==json.loads((audit/'paired.json').read_bytes()),'paired reconciliation')
    return dict(reservation=LOCK,source=SOURCE,training_hashes=h,audit_hashes=files,
                budget=dict(primary=4800,replay=32,positions=19791872,arm_cpu_seconds=cpu,
                            additional_training_authorized=False,available_positions=0),
                comparison=results,promotion=False)


if __name__=='__main__':
    print(json.dumps(close(Path(sys.argv[1])),indent=2,allow_nan=False))
