"""One reserved F87 run. Separate optimizer states, shared initializations per seed."""
from copy import deepcopy
import os
from pathlib import Path
import resource
import sys
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

import plan87 as d
from train86 import objective as original,snapshot
from evaluate80 import setup
from language79 import install
from model import equal,require
from neural84 import Adapter,encode,frozen

STEPS,REPLAY,BATCH = 1200,8,16
SEEDS = d.SEEDS
MODES = d.MODES
MANIFEST = 'd8a827933da8aef17aa1c2b43302dd8871614830731f57d76fecbb3f45a0c2c4'
WEIGHTS = {'a':'eb6e72e3683fb35a928fa87bb1ddca94c22434ccdd1374b58037748a8afec146',
           'b':'2f126da48249915ef5316dbd1b24b48e37dd1749060475f089665029d443f219'}


def objective(logp,target,mode,teacher=None):
    require(mode in MODES,'objective')
    # Halfway between unweighted and F86 binary weights.
    loss = .5*(F.nll_loss(logp,target)+original(logp,target,'balanced'))
    if mode=='mild':
        return loss
    require(teacher is not None and not teacher.requires_grad,'frozen parent')
    # Preserve confidence only where the parent correctly predicts the label.
    # Use extra weight on true entailments. No penalty for improvements.
    before = teacher.exp().gather(1,target[:,None]).flatten()
    after = logp.exp().gather(1,target[:,None]).flatten()
    weight = (teacher.argmax(1)==target).float()*(1+(target==0).float())
    return loss + 2*(weight*F.relu(before-after).square()).mean()


def init(seed,parent):
    path = Path(parent)/(seed+'_balanced')/'weights.safetensors'
    require(d.c.filehash(path)==WEIGHTS[seed],'parent weights')
    torch.manual_seed(SEEDS[seed])
    head = Adapter()
    head.load_state_dict(load_file(str(path)),strict=True)
    return head,torch.optim.AdamW(head.parameters(),lr=.00085,foreach=False)


def advance(head,opt,backbone,rows,plan,start,end,trace,mode,teacher):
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
        baseline = teacher(*inputs) if teacher is not None else None
        loss = objective(head(*inputs),target,mode,baseline)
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
                 source=os.environ['GITHUB_SHA'],reservation=os.environ['F87_RESERVATION'])
    rows = train+synthetic
    out.mkdir()
    head,opt = init(seed,parent)
    teacher = deepcopy(head).eval().requires_grad_(False) if mode=='guarded' else None
    trace = []
    cut = STEPS-REPLAY
    first = advance(head,opt,backbone,rows,plan,0,cut,trace,mode,teacher)
    torch.save(snapshot(head,opt,cut,scope),out/'resume.pt')
    last = advance(head,opt,backbone,rows,plan,cut,STEPS,trace,mode,teacher)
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
    repeated = advance(resumed,other,backbone,rows,plan,cut,STEPS,trace,mode,teacher)
    require(last==repeated and equal(final,snapshot(resumed,other,STEPS,scope)),'exact recovery')
    require(trace==plan+plan[cut:] and len(opt.state)==13,'ledger')
    record = dict(scope=scope,primary=STEPS,replay=REPLAY,positions=len(trace)*4096,
                  cpu=time.process_time()-start,losses=first+last+repeated,
                  parameters=sum(t.numel() for t in head.parameters()),recovery=True,promotion=False)
    (out/'ledger.json').write_bytes(d.c.canonical(record))
    print('F87_TRAINED',seed,mode,len(trace),record['parameters'],record['cpu'],flush=True)


def main(root,cache,out,parent):
    require(len(os.environ['F87_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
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
