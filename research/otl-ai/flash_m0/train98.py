"""F98 conservative symmetric margin correction with clause retention."""
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import sys
import time
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from model import require,equal
from neural84 import encode,frozen,Adapter
from train87 import init as old_init,setup,snapshot
from language79 import install
import plan98 as d
from panel91 import groups

WEIGHTS={'a':'348b88be78f0edd54d13b507cd42c7cdd905bf9dfc47510ec6ead3c9641dbd46',
         'b':'755b15ef9244ec3fd800beba823518a4e5401819f3242e1760d835f728f9dedb'}


def init(seed,parent):
    import hashlib
    path=parent/(seed+'_control')/'weights.safetensors'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==WEIGHTS[seed],'F93 weights')
    torch.manual_seed(d.SEEDS[seed])
    head=Adapter()
    head.load_state_dict(load_file(str(path)),strict=True)
    return head,torch.optim.AdamW(head.parameters(),lr=.00012,foreach=False)


def rank(z):
    z=z.reshape(-1,3,3)
    diag=z.diagonal(dim1=1,dim2=2)
    mask=~torch.eye(3,dtype=torch.bool,device=z.device)
    return F.relu(.3+z-diag[:,None,:])[:,mask].mean()


def contextual_teacher(old,recent,target):
    recent_ok=recent.argmax(1)==target
    old_ok=old.argmax(1)==target
    selected=torch.where(recent_ok[:,None],recent,old)
    valid=recent_ok|old_ok
    return selected,valid


def nc_margin(logp,y):
    delta=logp[:,1]-logp[:,2]
    return torch.where(y==1,delta,-delta)


def objective(logp,target,old,role,clause,ct,mode,clause_teacher):
    require(mode in d.MODES and target.tolist()==[0,1,2]*5+[1],'matched labels')
    require(ct.numel()==12 and ct.tolist().count(1)==8,'clause labels')
    gold=logp.gather(1,target[:,None]).squeeze(1)
    mask=F.one_hot(target,3).bool()
    rival=logp.masked_fill(mask,-1e4).amax(1)
    margin=gold-rival
    correct=role.argmax(1)==target
    teacher_margin=role.gather(1,target[:,None]).squeeze(1)-role.masked_fill(mask,-1e4).amax(1)
    # Equal supervision per class, irrespective of mistake frequency.
    # Correct parent contexts retain their entire probability distribution.
    retain=F.kl_div(logp,role.exp(),reduction='none').sum(1)
    guard=F.relu(teacher_margin.clamp(0,4)-margin).square()
    correction=F.relu(.15-margin).square()
    terms=[]
    for y in range(3):
        own=target==y
        good=own&correct
        bad=own&~correct
        terms.append(4*(retain*good).sum()/good.sum().clamp_min(1)
                     +2*(guard*good).sum()/good.sum().clamp_min(1)
                     +.15*(correction*bad).sum()/bad.sum().clamp_min(1))
    loss=torch.stack(terms).mean()+.05*rank(logp[:9])
    # Preserve the clause reasoning model even when gold clause labels differ.
    loss=loss+F.kl_div(clause,clause_teacher.exp(),reduction='batchmean')
    if mode=='neutral':
        # Symmetric pairwise N/C repair; never extra loss for neutral alone.
        eligible=(target!=0)&~correct
        signed=nc_margin(logp,target)
        loss=loss+.05*(F.relu(.15-signed).square()*eligible).sum()/eligible.sum().clamp_min(1)
        loss=loss+F.kl_div(clause,clause_teacher.exp(),reduction='batchmean')
    return loss


def advance(head,opt,backbone,old,role,natural,fit,plan,start,end,trace,mode):
    losses=[]
    for i in range(start,end):
        b=plan[i]
        block=fit[b['role']]
        batch=block+[natural[j] for j in b['natural']]
        pieces=d.clauses(block)
        require(len(batch)==16 and len(pieces)==12 and len(trace)<608,'budget')
        x,z=encode(backbone,batch),encode(backbone,pieces)
        require(x[-1].numel()<=2048 and z[-1].numel()<=1536,'position bound')
        target=torch.tensor([r['label'] for r in batch])
        ct=torch.tensor([r['label'] for r in pieces])
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            p,q=old(*x),role(*x)
            clause_teacher=role(*z)
        loss=objective(head(*x),target,p,q,head(*z),ct,mode,clause_teacher)
        require(torch.isfinite(loss).item(),'finite loss')
        loss.backward()
        install(head,opt,i+1)
        trace.append(b)
        losses.append(float(loss.detach()))
    return losses


def arm(seed,mode,backbone,natural,fit,out,parent,earlier,manifest):
    start=time.process_time()
    plan=d.plan(seed,natural)
    scope=dict(seed=seed,mode=mode,manifest=d.hash_rows(manifest),plan=d.hash_rows(plan),
               source=os.environ['GITHUB_SHA'],reservation=os.environ['F98_RESERVATION'])
    out.mkdir()
    head,opt=init(seed,parent)
    role=deepcopy(head).eval().requires_grad_(False)
    old=old_init(seed,earlier)[0].eval().requires_grad_(False)
    args=(backbone,old,role,natural,fit,plan)
    trace=[]
    cut=d.STEPS-d.REPLAY
    first=advance(head,opt,*args,0,cut,trace,mode)
    torch.save(snapshot(head,opt,cut,scope),out/'resume.pt')
    last=advance(head,opt,*args,cut,d.STEPS,trace,mode)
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
    replay=advance(resumed,other,*args,cut,d.STEPS,trace,mode)
    require(last==replay and equal(final,snapshot(resumed,other,d.STEPS,scope)),'exact recovery')
    require(trace==plan+plan[cut:] and len(opt.state)==13,'ledger')
    require(all(p.grad is None for m in (backbone,old,role) for p in m.parameters()),'frozen teachers')
    info=dict(scope=scope,primary=d.STEPS,replay=d.REPLAY,positions=len(trace)*7168,
              losses=first+last+replay,cpu=time.process_time()-start,recovery=True,
              parameters=sum(p.numel() for p in head.parameters()),promotion=False)
    (out/'ledger.json').write_text(json.dumps(info,sort_keys=True,allow_nan=False))
    print('F98_TRAINED',seed,mode,len(trace),info['cpu'],flush=True)


def main(root,cache,out,parent,earlier,held94,held95):
    require(len(os.environ['F98_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    natural,_,manifest=d.preflight(root,cache,held94,held95)
    require(d.hash_rows(manifest)==os.environ['F98_MANIFEST'],'preflight')
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,separators=(',',':')))
    for seed in d.SEEDS:
        backbone=frozen(root,seed)
        for mode in d.MODES:
            arm(seed,mode,backbone,natural,groups('fit'),out/(seed+'_'+mode),parent,earlier,manifest)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
