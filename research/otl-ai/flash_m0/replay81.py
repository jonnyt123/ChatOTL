"""Replay saved ridge coefficients and verify the normal equations without a fit."""
import hashlib
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from learn81 import WEIGHTS,REG,setup,net,align,hidden
import panel81 as p


def check(ok,why):
    if not ok:
        raise ValueError(why)


def predict(state,x):
    # Independent kernel formulation, split into fixed-size blocks.
    train = state['train']
    a = train.square().sum(1)
    outputs = []
    for block in x.split(256):
        d = block.square().sum(1,keepdim=True)+a-2*(block@train.T)
        outputs.append(torch.exp(-d.clamp_min(0)/state['scale'])@state['alpha'])
    return torch.cat(outputs)


@torch.inference_mode()
def replay(folder,root,dest):
    setup('portable')
    data = json.loads((folder/'results.json').read_bytes())
    training = p.fit()
    target = torch.tensor([[float(i==r['label']) for i in range(3)] for r in training],dtype=torch.double)
    rows = p.fresh()+p.panel80.build()
    import stress81
    stress = stress81.build()
    cut = len(rows)
    rows.extend(stress)
    results = {}
    pairs = [(s+'.',r['b']) for r in rows for s in r['a'][:-1].split('. ')]
    unique = list(dict.fromkeys(pairs))
    lookup = {k:i for i,k in enumerate(unique)}
    take = [lookup[k] for k in pairs]
    keys = [(r['a'],r['b']) for r in training]+unique
    alignment = align(keys,data['vocabulary'])
    n = len(training)
    votes = []
    for block in alignment[n:].split(256):
        dist = torch.cdist(block,alignment[:n]).square().round()
        mask = (dist==dist.min(1,keepdim=True).values).double()
        votes.append(mask@target/mask.sum(1,keepdim=True))
    per = torch.cat(votes)[take].reshape(-1,2,3)
    y = (per-per[:,:,1:2]).amax(1).argmax(1).tolist()
    old = data['predictions']['alignment_knn']
    check(y[:cut]==old['fresh']+old['legacy'],'knn')
    results['alignment_knn'] = y[cut:]
    for seed,h in WEIGHTS.items():
        path = root/('context_control_'+seed)/'weights.safetensors'
        check(hashlib.sha256(path.read_bytes()).hexdigest()==h,'frozen seed')
        model = net.BindingNet().requires_grad_(False).eval()
        model.load_state_dict(load_file(str(path)))
        vectors,_ = hidden(model,keys)
        for kind in ('hidden','combined'):
            name = kind+'_'+seed
            x = vectors if kind=='hidden' else torch.cat([alignment,vectors*data['ratio_'+seed]],1)
            state = load_file(str(folder/(name+'.safetensors')))
            check(state['alpha'].shape==(n,3) and torch.equal(x[:n],state['train']),'feature parity')
            output = predict(state,x)
            residual = float((output[:n]+REG*state['alpha']-target).abs().max())
            check(residual<=1e-8,'normal equation')
            scores = output[n:][take].reshape(-1,2,3)
            votes = (scores-scores[:,:,1:2]).max(dim=1).values.argmax(1)
            stored = data['predictions'][name]
            results[name] = votes[cut:].tolist()
            check(votes[:cut].tolist()==stored['fresh']+stored['legacy'],'prediction parity')
            print('REPLAY',name,residual,cut,flush=True)
    dest.write_text(json.dumps(dict(predictions=results,optimizer_updates=0,promotion=False))+'\n')


if __name__=='__main__':
    replay(*map(Path,sys.argv[1:]))
