"""One reserved F84 run. Separate optimizer states, shared initializations per seed."""
import json
import os
from pathlib import Path
import random
import resource
import sys
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

import corpus84 as d
from evaluate80 import setup
from language79 import install
from model import equal,require
from neural84 import Adapter,encode,frozen

STEPS,REPLAY,BATCH = 1200,8,16
SEEDS = {'a':84031,'b':84067}
MODES = ('natural','transfer')
MANIFEST = '604a2286d9d5fe47ec1d7c90e517ed54791d2ac1447df13fa8e653333e34eaf0'


def schedule(seed,mode,n,m):
    require(mode in MODES and n>=BATCH and m>=BATCH,'schedule scope')
    rng = random.Random(SEEDS[seed])
    plan = []
    for _ in range(STEPS):
        original = rng.sample(range(n),BATCH)
        auxiliary = [n+i for i in rng.sample(range(m),BATCH//2)]
        plan.append(original if mode=='natural' else original[:BATCH//2]+auxiliary)
    return plan


def init(seed):
    torch.manual_seed(SEEDS[seed])
    head = Adapter()
    return head,torch.optim.AdamW(head.parameters(),lr=.00085,foreach=False)


def snapshot(head,opt,step,scope):
    return dict(model=head.state_dict(),optimizer=opt.state_dict(),step=step,
                rng=torch.get_rng_state(),scope=scope)


def advance(head,opt,backbone,rows,plan,start,end,trace):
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
        loss = F.nll_loss(head(*inputs),target)
        require(bool(torch.isfinite(loss)),'loss')
        loss.backward()
        install(head,opt,i+1)
        trace.append(ids)
        losses.append(loss.item())
    return losses


def train_arm(seed,mode,backbone,train,synthetic,out):
    start = time.process_time()
    plan = schedule(seed,mode,len(train),len(synthetic))
    scope = dict(seed=seed,mode=mode,manifest=MANIFEST,plan=d.c.digest(d.c.canonical(plan)),
                 source=os.environ['GITHUB_SHA'],reservation=os.environ['F84_RESERVATION'])
    rows = train+synthetic
    out.mkdir()
    head,opt = init(seed)
    trace = []
    cut = STEPS-REPLAY
    first = advance(head,opt,backbone,rows,plan,0,cut,trace)
    torch.save(snapshot(head,opt,cut,scope),out/'resume.pt')
    last = advance(head,opt,backbone,rows,plan,cut,STEPS,trace)
    final = snapshot(head,opt,STEPS,scope)
    torch.save(final,out/'final.pt')
    save_file(head.state_dict(),str(out/'weights.safetensors'))
    require(equal(load_file(str(out/'weights.safetensors')),head.state_dict()),'storage')
    resumed,other = init(seed)
    saved = torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
    require(saved['scope']==scope and saved['step']==cut,'recovery scope')
    resumed.load_state_dict(saved['model'])
    other.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['rng'])
    repeated = advance(resumed,other,backbone,rows,plan,cut,STEPS,trace)
    require(last==repeated and equal(final,snapshot(resumed,other,STEPS,scope)),'exact recovery')
    require(trace==plan+plan[cut:] and len(opt.state)==13,'ledger')
    record = dict(scope=scope,primary=STEPS,replay=REPLAY,positions=len(trace)*4096,
                  cpu=time.process_time()-start,losses=first+last+repeated,
                  parameters=sum(t.numel() for t in head.parameters()),recovery=True,promotion=False)
    (out/'ledger.json').write_bytes(d.c.canonical(record))
    print('F84_TRAINED',seed,mode,len(trace),record['parameters'],record['cpu'],flush=True)


def main(root,cache,out):
    require(len(os.environ['F84_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    train,synthetic,_,manifest = d.load(root,cache)
    require(d.c.digest(d.c.canonical(manifest))==MANIFEST,'preflight mismatch')
    (out/'manifest.json').write_bytes(d.c.canonical(manifest))
    for seed in SEEDS:
        backbone = frozen(root,seed)
        for mode in MODES:
            train_arm(seed,mode,backbone,train,synthetic,out/(seed+'_'+mode))
        require(all(t.grad is None for t in backbone.parameters()),'backbone frozen')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
