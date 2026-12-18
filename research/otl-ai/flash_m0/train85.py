"""One reserved F85 run. Separate optimizer states, shared initializations per seed."""
import json
import os
from pathlib import Path
import resource
import sys
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

import corpus85 as d
from evaluate80 import setup
from language79 import install
from model import equal,require
from neural84 import Adapter,encode,frozen

STEPS,REPLAY,BATCH = 1200,8,16
SEEDS = {'a':85031,'b':85067}
MODES = ('control','contrast')
MANIFEST = '5bc6fb43325b363590603e5f5f59ea0022824e00e4b527a3fc70dcc1a7107ad2'
WEIGHTS = {'a':'7ace48f97ba45ae8d8cffed2ff8c709ec76171ce5db41a793544c5beb97d0c20',
           'b':'6ad3a6cf2fedbd47c998a2292925a83bac9d70eb452fd0a8124f2177625e707c'}


def objective(logp,target,mode):
    require(mode in MODES,'objective')
    loss = F.nll_loss(logp,target)
    # Only the four high-overlap slots participate in the auxiliary loss.
    labels = target[10:14]
    mask = labels!=0
    if mode=='contrast' and mask.any():
        loss = loss + .10*F.cross_entropy(logp[10:14,1:][mask],labels[mask]-1)
    return loss


def init(seed,parent):
    path = Path(parent)/(seed+'_transfer')/'weights.safetensors'
    require(d.c.filehash(path)==WEIGHTS[seed],'parent weights')
    torch.manual_seed(SEEDS[seed])
    head = Adapter()
    head.load_state_dict(load_file(str(path)),strict=True)
    return head,torch.optim.AdamW(head.parameters(),lr=.00085,foreach=False)


def snapshot(head,opt,step,scope):
    return dict(model=head.state_dict(),optimizer=opt.state_dict(),step=step,
                rng=torch.get_rng_state(),scope=scope)


def advance(head,opt,backbone,rows,plan,start,end,trace,mode):
    losses = []
    for i in range(start,end):
        require(0<=i<STEPS and len(trace)<STEPS+REPLAY,'step bound')
        ids = plan[i]
        batch = [rows[j] for j in ids]
        require(len(set(ids))==BATCH and len(ids)==BATCH,'batch')
        inputs = encode(backbone,batch)
        require(inputs[-1].numel()<=2048,'position bound')
        target = torch.tensor([r['label'] for r in batch])
        opt.zero_grad(set_to_none=True)
        loss = objective(head(*inputs),target,mode)
        require(bool(torch.isfinite(loss)),'loss')
        loss.backward()
        install(head,opt,i+1)
        trace.append(ids)
        losses.append(loss.item())
    return losses


def train_arm(seed,mode,backbone,train,synthetic,out,parent):
    start = time.process_time()
    plan = d.schedule(seed)
    scope = dict(seed=seed,mode=mode,manifest=MANIFEST,plan=d.c.digest(d.c.canonical(plan)),
                 source=os.environ['GITHUB_SHA'],reservation=os.environ['F85_RESERVATION'])
    rows = train+synthetic
    out.mkdir()
    head,opt = init(seed,parent)
    trace = []
    cut = STEPS-REPLAY
    first = advance(head,opt,backbone,rows,plan,0,cut,trace,mode)
    torch.save(snapshot(head,opt,cut,scope),out/'resume.pt')
    last = advance(head,opt,backbone,rows,plan,cut,STEPS,trace,mode)
    final = snapshot(head,opt,STEPS,scope)
    torch.save(final,out/'final.pt')
    save_file(head.state_dict(),str(out/'weights.safetensors'))
    require(equal(load_file(str(out/'weights.safetensors')),head.state_dict()),'storage')
    resumed,other = init(seed,parent)
    saved = torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
    require(saved['scope']==scope and saved['step']==cut,'recovery scope')
    resumed.load_state_dict(saved['model'])
    other.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['rng'])
    repeated = advance(resumed,other,backbone,rows,plan,cut,STEPS,trace,mode)
    require(last==repeated and equal(final,snapshot(resumed,other,STEPS,scope)),'exact recovery')
    require(trace==plan+plan[cut:] and len(opt.state)==13,'ledger')
    record = dict(scope=scope,primary=STEPS,replay=REPLAY,positions=len(trace)*4096,
                  cpu=time.process_time()-start,losses=first+last+repeated,
                  parameters=sum(t.numel() for t in head.parameters()),recovery=True,promotion=False)
    (out/'ledger.json').write_bytes(d.c.canonical(record))
    print('F85_TRAINED',seed,mode,len(trace),record['parameters'],record['cpu'],flush=True)


def main(root,cache,out,parent):
    require(len(os.environ['F85_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    train,synthetic,_,manifest = d.load(root,cache)
    require(d.c.digest(d.c.canonical(manifest))==MANIFEST,'preflight mismatch')
    (out/'manifest.json').write_bytes(d.c.canonical(manifest))
    for seed in SEEDS:
        backbone = frozen(root,seed)
        for mode in MODES:
            train_arm(seed,mode,backbone,train,synthetic,out/(seed+'_'+mode),parent)
        require(all(t.grad is None for t in backbone.parameters()),'backbone frozen')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
