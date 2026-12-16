"""Evaluate a fixed partial-match symmetry at inference using stored F82 weights."""
from pathlib import Path
import json
import sys
import torch
from safetensors.torch import load_file
from replay81 import predict,setup,check
from learn82 import features,augment,split
from role82 import Encoder
import holdout82
import panel82 as p


def symmetric(x):
    y = x.clone()
    y[:,:2] = x[:,:2].sort(dim=1,descending=True).values
    return y


@torch.inference_mode()
def run(folder,root,dest):
    setup('portable')
    state = json.loads((folder/'encoder.json').read_bytes())
    old = json.loads((folder/'results.json').read_bytes())
    tests = dict(p.panels(),holdout=holdout82.build())
    rows,_ = p.fit()
    n = len(rows)
    keys,take,x = features(rows,tests,Encoder(state))
    check(torch.equal(symmetric(x[:n]),x[:n]),'fit invariant')
    out = dict(optimizer_updates=0,additional_fits=0,promotion=False,predictions={})
    for name in ('role','flash_a','flash_b'):
        z = x if name=='role' else augment(root,name[-1],keys,x,n)
        weights = load_file(str(folder/(name+'.safetensors')))
        check(torch.equal(weights['train'],z[:n]),'stored training features')
        for variant,q in [('base',z[n:]),('symmetric',symmetric(z[n:]))]:
            scores = predict(weights,q)[take]
            values = (scores-scores[:,:,1:2]).amax(1).argmax(1).tolist()
            output = split(values,tests)
            if variant=='base':
                check(all(output[k]==v for k,v in old['predictions'][name].items()),'baseline')
            out['predictions'][name+'_'+variant] = output
    dest.write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
