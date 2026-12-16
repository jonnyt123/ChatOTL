"""Independent kernel equation replay. No optimizer, solve, or refitting."""
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from replay81 import predict,REG,setup,check
from learn82 import NAMES,features,augment,split
from role82 import Encoder
import panel82 as p
import audit82


@torch.inference_mode()
def replay(folder,root,dest):
    setup('portable')
    data = json.loads((folder/'results.json').read_bytes())
    report = audit82.run(folder/'results.json')
    rows,_ = p.fit()
    tests = p.panels()
    encoder = Encoder(json.loads((folder/'encoder.json').read_bytes()))
    keys,take,x = features(rows,tests,encoder)
    n = len(rows)
    target = torch.tensor([[float(i==r['label']) for i in range(3)] for r in rows],dtype=torch.double)
    report['replay']={}
    for name in NAMES:
        z = x[:,:3] if name=='without_action' else x if name=='role' else augment(root,name[-1],keys,x,n)
        state = load_file(str(folder/(name+'.safetensors')))
        check(torch.equal(z[:n],state['train']) and state['alpha'].shape==(n,3),'training features')
        check(abs(float(state['scale'])-float(2*z[:n].var(0,unbiased=False).sum()))<1e-10,'scale')
        scores = predict(state,z)
        residual = float((scores[:n]+REG*state['alpha']-target).abs().max())
        check(residual<1e-8,'normal equation')
        a,b = scores[n:][take].unbind(1)
        pred = torch.maximum(a-a[:,1:2],b-b[:,1:2]).argmax(1).tolist()
        check(split(pred,tests)==data['predictions'][name],'prediction parity')
        report['replay'][name]=dict(residual=residual,exact=len(pred))
        print('F82_REPLAY',name,residual,len(pred),flush=True)
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    replay(*map(Path,sys.argv[1:]))
