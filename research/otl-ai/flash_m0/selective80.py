"""Evaluate selective routing without assigning neutral to abstained rows."""
import json
import sys
from pathlib import Path
from route80 import select
from panel80 import build, digest


def routed(rows):
    pairs = []
    for row in rows:
        parts = [s+'.' for s in row['a'][:-1].split('. ')]
        i = select(parts,row['b'])
        pairs.append(None if i is None else (parts[i],row['b']))
    return pairs


def score(path):
    import torch
    from safetensors.torch import load_file
    import hashlib
    from evaluate80 import WEIGHTS, setup, net
    setup('portable')
    rows = build()
    pairs = routed(rows)
    keys = list(dict.fromkeys(x for x in pairs if x is not None))
    result = dict(panel=digest(rows),optimizer_updates=0,promotion=False,predictions={})
    with torch.inference_mode():
        for seed,h in WEIGHTS.items():
            f = path/('context_control_'+seed)/'weights.safetensors'
            if hashlib.sha256(f.read_bytes()).hexdigest()!=h:
                raise ValueError('weights')
            model = net.BindingNet().requires_grad_(False).eval()
            model.load_state_dict(load_file(str(f)))
            out = {}
            for i in range(0,len(keys),32):
                batch = keys[i:i+32]
                x = net.batch([dict(a=a,b=b) for a,b in batch],True)[0]
                logits = model(*x)[0]
                if not torch.isfinite(logits).all():
                    raise ValueError('nonfinite')
                out.update(zip(batch,logits.argmax(1).tolist(),strict=True))
            result['predictions'][seed] = [out[k] if k else None for k in pairs]
    return result


if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(score(Path(sys.argv[1])))+'\n')
