"""F82 frozen feature experiment with a learned role encoder and four ridge solves."""
import hashlib
import json
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file,save_file
import learn81 as prior
import panel82 as p
import role82

NAMES = ('without_action','role','flash_a','flash_b')


def features(train,tests,encoder):
    rows = [r for panel in tests.values() for r in panel]
    clauses = [(s+'.',r['b']) for r in rows for s in r['a'][:-1].split('. ')]
    unique = list(dict.fromkeys(clauses))
    idx = {k:i for i,k in enumerate(unique)}
    take = torch.tensor([idx[k] for k in clauses]).view(len(rows),2)
    keys = [(r['a'],r['b']) for r in train]+unique
    x = torch.tensor([encoder.features(*k) for k in keys],dtype=torch.double)
    return keys,take,x


def augment(root,seed,keys,x,n):
    path = root/('context_control_'+seed)/'weights.safetensors'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=prior.WEIGHTS[seed]:
        raise ValueError('frozen source')
    model = prior.net.BindingNet().requires_grad_(False).eval()
    model.load_state_dict(load_file(str(path)),strict=True)
    h,_ = prior.hidden(model,keys)
    ratio = (x[:n].var(0).sum()/h[:n].var(0).sum()).sqrt()
    return torch.cat((x,h*ratio),1)


def split(values,tests):
    out = {}
    start = 0
    for key,rows in tests.items():
        end = start+len(rows)
        out[key] = values[start:end]
        start = end
    if len(values)!=start:
        raise ValueError('coverage')
    return out


@torch.inference_mode()
def run(root,out):
    prior.setup('portable')
    rows,tags = p.fit()
    tests = p.panels()
    p.check(rows,tests)
    state = role82.fit(tags)
    (out/'encoder.json').write_text(json.dumps(state))
    keys,take,x = features(rows,tests,role82.Encoder(state))
    n = len(rows)
    y = torch.tensor([r['label'] for r in rows])
    result = dict(optimizer_updates=0,promotion=False,train=p.old.digest(rows),
                  panels={k:p.old.digest(v) for k,v in tests.items()},predictions={})
    for name in NAMES:
        z = x[:,:3] if name=='without_action' else x if name=='role' else augment(root,name[-1],keys,x,n)
        scores,weights = prior.classify(z[:n],z[n:],y)
        f = out/(name+'.safetensors')
        save_file(weights,str(f))
        restored = load_file(str(f))
        if not all(torch.equal(restored[k],v) for k,v in weights.items()):
            raise ValueError('storage parity')
        pred = split(prior.aggregate(scores[take]),tests)
        result['predictions'][name] = pred
        print('F82',name,{k:p.prev.metrics(tests[k],v)['correct'] for k,v in pred.items()},flush=True)
    (out/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
