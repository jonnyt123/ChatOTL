"""Frozen inference only, without task labels or group metadata in model inputs."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
import language71 as net
from numerical79 import setup
from panel80 import build, digest, metrics

WEIGHTS = {'a':'4981815b5324f39a8bc210763afd7751ee6223357fd083f9da0bf489c84d9e5e',
           'b':'493a110daeef699858cccf2062f5cf68de05463adf194e915802438246f79975'}


def evaluate(model, rows):
    def infer(pairs):
        batch = [dict(a=a,b=b) for a,b in pairs]
        return model(*net.batch(batch,True)[0])[0]
    originals = [(r['a'],r['b']) for r in rows]
    parts = [a[:-1].split('. ') for a,b in originals]
    clauses = [(s+'.',b) for (a,b),ss in zip(originals,parts,strict=True) for s in ss]
    keys = list(dict.fromkeys(originals+clauses))
    logits = torch.cat([infer(keys[i:i+32]) for i in range(0,len(keys),32)])
    sample = list(range(0,len(keys),127))
    single = torch.cat([infer([keys[i]]) for i in sample])
    delta = float((single-logits[sample]).abs().max())
    if not torch.isfinite(logits).all() or delta>2e-5 or not torch.equal(single.argmax(1), logits[sample].argmax(1)):
        raise ValueError('inference parity')
    idx = {k:i for i,k in enumerate(keys)}
    base = logits[[idx[k] for k in originals]].double()
    reverse = logits[[idx[(y+'. '+x+'.',b)] for (x,y),(_,b) in zip(parts,originals,strict=True)]]
    per = logits[[idx[k] for k in clauses]].double().reshape(-1,2,3)
    # Prefer the clause with strongest evidence for a non-neutral answer.
    strength = per[:,:,(0,2)].amax(-1)-per[:,:,1]
    chosen = per[torch.arange(len(rows)), strength.argmax(1)]
    ties = strength[:,0] == strength[:,1]
    chosen[ties] = per[ties].mean(1)
    outputs = dict(whole=base, order_mean=(base+reverse)/2, strongest_clause=chosen)
    return dict(parity_samples=len(sample),max_delta=delta,
                predictions={k:v.argmax(1).tolist() for k,v in outputs.items()})


@torch.inference_mode()
def run(root):
    setup('portable')
    rows = build()
    result = dict(panel=digest(rows),weights=WEIGHTS,models={},optimizer_updates=0,promotion=False)
    for seed,h in WEIGHTS.items():
        path = root/('context_control_'+seed)/'weights.safetensors'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=h:
            raise ValueError('weight fingerprint')
        model = net.BindingNet().requires_grad_(False).eval()
        model.load_state_dict(load_file(str(path)),strict=True)
        report = evaluate(model, rows)
        report['metrics'] = {k:metrics(rows,y) for k,y in report['predictions'].items()}
        print(seed,report['metrics'],flush=True)
        result['models'][seed] = report
    return result


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),allow_nan=False)+'\n')
