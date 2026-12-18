"""Independent read-only scoring. Reconstruct data and verify both checkpoint states."""
import json
import math
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from model import equal,require
import train84 as t
import corpus84 as d
from neural84 import Adapter,encode,frozen
from verify63_continuation import verify_manifest


def read(p):
    return json.loads(p.read_bytes())


def restore(folder,scope):
    book = read(folder/'ledger.json')
    require(book['scope']==scope and book['primary']==1200 and book['replay']==8
            and book['positions']==4947968 and book['promotion'] is False
            and 0<book['cpu']<3600 and book['recovery'] is True,'ledger')
    values = book['losses']
    require(len(values)==1208 and all(math.isfinite(x) and x>=0 for x in values)
            and values[-16:-8]==values[-8:],'loss history')
    model = Adapter().eval()
    params = list(model.parameters())
    require(sum(w.numel() for w in params)==book['parameters'],'capacity')
    for file,step in (('resume.pt',1192),('final.pt',1200)):
        ck = torch.load(folder/file,map_location='cpu',weights_only=True)
        require(ck['step']==step and ck['scope']==scope and ck['rng'].dtype==torch.uint8,'identity')
        model.load_state_dict(ck['model'],strict=True)
        states = ck['optimizer']['state']
        require(set(states)==set(range(13)) and all(torch.isfinite(w).all() for w in params),'weights')
        for i,w in enumerate(params):
            s = states[i]
            require(s['step'].item()==step and (s['exp_avg_sq']>=0).all(),'moments')
            for k in ('exp_avg','exp_avg_sq'):
                require(s[k].shape==w.shape and s[k].dtype==w.dtype==torch.float32
                        and torch.isfinite(s[k]).all(),'optimizer tensor')
    require(equal(load_file(str(folder/'weights.safetensors')),model.state_dict()),'weight parity')
    return model,book['cpu']


def digits(values):
    return ''.join(map(str,values))


@torch.no_grad()
def score(backbone,models,rows,split):
    # Natural pairs always use the complete original text. For the synthetic
    # benchmark only, also score separate clauses under identical pooling.
    def infer(batch):
        x = encode(backbone,batch)
        return torch.stack([x[0]]+[m(*x) for m in models])
    if split:
        expanded = [dict(a=part+'.',b=r['b']) for r in rows for part in r['a'][:-1].split('. ')]
        require(len(expanded)==len(rows)*2,'binary clauses')
    else:
        expanded = rows
    values = torch.cat([infer(expanded[i:i+48]) for i in range(0,len(expanded),48)],dim=1)
    singles = torch.cat([infer([r]) for r in expanded[:24]],dim=1)
    delta = (singles-values[:,:24]).abs().max().item()
    require(torch.isfinite(values).all() and delta<=2e-5 and
            torch.equal(singles.argmax(-1),values[:,:24].argmax(-1)),'padding parity')
    if split:
        margins = values-values[:,:,1:2]
        values = margins.reshape(3,len(rows),2,3).amax(2)
    y = torch.tensor([r['label'] for r in rows])
    out = {}
    for name,z in zip(('frozen','natural','transfer'),values,strict=True):
        pred = z.argmax(1)
        nll = -z.double().log_softmax(1)[torch.arange(len(rows)),y].mean().item()
        out[name] = dict(pred=digits(pred.tolist()),correct=int((pred==y).sum()),nll=nll)
    return dict(scores=out,max_delta=delta)


def run(root,cache,trained,out):
    t.setup('portable')
    files = verify_manifest(trained)
    train,aux,panels,manifest = d.load(root,cache)
    require(d.c.canonical(manifest)==(trained/'manifest.json').read_bytes()
            and files['manifest.json']==t.MANIFEST,'manifest')
    source = (trained/'source.txt').read_text().strip()
    reservation = (trained/'reservation.txt').read_text().strip()
    records = {}
    total = 0.
    for seed in t.SEEDS:
        backbone = frozen(root,seed)
        models = []
        for mode in t.MODES:
            plan = t.schedule(seed,mode,len(train),len(aux))
            scope = dict(seed=seed,mode=mode,manifest=t.MANIFEST,plan=d.c.digest(d.c.canonical(plan)),
                         source=source,reservation=reservation)
            head,cpu = restore(trained/(seed+'_'+mode),scope)
            total += cpu
            models.append(head)
        for name,rows in panels.items():
            for split in ([False,True] if name in ('action','challenge') else [False]):
                key = name+('_clauses' if split else '')
                if key not in records:
                    records[key] = dict(labels=digits([r['label'] for r in rows]),
                                        high=digits([int(d.overlap(r)) for r in rows]),seeds={})
                result = score(backbone,models,rows,split)
                records[key]['seeds'][seed] = result
                print('F84_SCORE',seed,key,len(rows),{k:v['correct'] for k,v in result['scores'].items()},flush=True)
    require(total<3600,'CPU budget')
    data = dict(panels=records,training_hashes=files,source=source,reservation=reservation,
                arm_cpu_seconds=total,training_updates=4832,positions=19791872,
                audit_updates=0,promotion=False)
    out.write_bytes(d.c.canonical(data))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
