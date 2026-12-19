"""Four bounded continuation arms. Keep previous weights immutable."""
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import sys
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from model import require, equal
from neural84 import encode, frozen
from train87 import init, setup, snapshot
from language79 import install
import plan91 as d
from panel91 import groups


def objective(logp,target,teacher,mode):
    require(mode in d.MODES and target[:6].tolist()==[0,1,2]*2,'matched labels')
    loss = F.nll_loss(logp,target) + .5*F.kl_div(logp[6:],teacher[6:].exp(),reduction='batchmean')
    if mode=='ce':
        return loss
    z = logp[:6].reshape(2,3,3)
    diagonal = z.diagonal(dim1=1,dim2=2)
    # Same hypothesis, varying evidence; rank the correct evidence above the
    # other two premises for each class, independently of overall label bias.
    mask = ~torch.eye(3,dtype=torch.bool,device=z.device)
    return loss + .5*F.relu(.3+z-diagonal[:,None,:])[:,mask].mean()


def advance(head,opt,backbone,teacher,natural,fit,plan,start,end,trace,mode):
    losses=[]
    for i in range(start,end):
        b=plan[i]
        batch=fit[b['role']]+[natural[j] for j in b['natural']]
        require(len(batch)==d.BATCH and len(trace)<d.STEPS+d.REPLAY,'budget')
        x=encode(backbone,batch)
        require(x[-1].numel()<=2048,'position bound')
        target=torch.tensor([r['label'] for r in batch])
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            before=teacher(*x)
        loss=objective(head(*x),target,before,mode)
        require(torch.isfinite(loss).item(),'finite')
        loss.backward()
        install(head,opt,i+1)
        trace.append(b)
        losses.append(float(loss.detach()))
    return losses


def arm(seed,mode,backbone,natural,fit,out,parent,manifest):
    start=time.process_time()
    plan=d.plan(seed)
    scope=dict(seed=seed,mode=mode,manifest=d.hash_rows(manifest),plan=d.hash_rows(plan),
               source=os.environ['GITHUB_SHA'],reservation=os.environ['F91_RESERVATION'])
    out.mkdir()
    head,opt=init(seed,parent)
    teacher=deepcopy(head).eval().requires_grad_(False)
    cut=d.STEPS-d.REPLAY
    trace=[]
    first=advance(head,opt,backbone,teacher,natural,fit,plan,0,cut,trace,mode)
    torch.save(snapshot(head,opt,cut,scope),out/'resume.pt')
    last=advance(head,opt,backbone,teacher,natural,fit,plan,cut,d.STEPS,trace,mode)
    final=snapshot(head,opt,d.STEPS,scope)
    torch.save(final,out/'final.pt')
    save_file(head.state_dict(),str(out/'weights.safetensors'))
    require(equal(load_file(str(out/'weights.safetensors')),head.state_dict()),'weight parity')
    resumed,other=init(seed,parent)
    saved=torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
    require(saved['scope']==scope and saved['step']==cut,'recovery scope')
    resumed.load_state_dict(saved['model'])
    other.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['rng'])
    replay=advance(resumed,other,backbone,teacher,natural,fit,plan,cut,d.STEPS,trace,mode)
    require(last==replay and equal(final,snapshot(resumed,other,d.STEPS,scope)),'recovery')
    require(trace==plan+plan[cut:] and len(opt.state)==13,'ledger')
    require(all(p.grad is None for p in backbone.parameters()),'frozen backbone')
    info=dict(scope=scope,primary=d.STEPS,replay=d.REPLAY,positions=len(trace)*4096,
              losses=first+last+replay,cpu=time.process_time()-start,recovery=True,
              parameters=sum(p.numel() for p in head.parameters()),promotion=False)
    (out/'ledger.json').write_text(json.dumps(info,sort_keys=True,allow_nan=False))
    print('F91_TRAINED',seed,mode,len(trace),info['cpu'],flush=True)


def main(root,cache,out,parent):
    require(len(os.environ['F91_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    natural,_,manifest=d.preflight(root,cache)
    require(d.hash_rows(manifest)==os.environ['F91_MANIFEST'],'preflight')
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,separators=(',',':')))
    for seed in d.SEEDS:
        backbone=frozen(root,seed)
        for mode in d.MODES:
            arm(seed,mode,backbone,natural,groups('fit'),out/(seed+'_'+mode),parent,manifest)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
