"""F97 error-conditioned recovery with correct-parent retention."""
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
import plan97 as d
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
    return head,torch.optim.AdamW(head.parameters(),lr=.00085,foreach=False)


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


def objective(logp,target,old,role,clause,ct,mode):
    require(mode in d.MODES and target.tolist()==[0,1,2]*5+[1],'matched labels')
    require(ct.numel()==12 and ct.tolist().count(1)==8,'clause labels')
    # Preserve the F93 distribution on correctly classified contexts. Use gold
    # supervision only where the teacher is wrong, without forcing a global bias.
    gold=logp.gather(1,target[:,None]).squeeze(1)
    correct=role.argmax(1)==target
    wrong=~correct
    old_correct=old.argmax(1)==target
    teacher=torch.where(correct[:,None],role,old)
    retain=F.kl_div(logp,teacher.exp(),reduction='none').sum(1)
    mask=F.one_hot(target,3).bool()
    margin=gold-logp.masked_fill(mask,-1e4).amax(1)
    floor=(role.gather(1,target[:,None]).squeeze(1)-role.masked_fill(mask,-1e4).amax(1)).clamp(0,3)
    guard=F.relu(floor-margin).square()
    loss=(2*retain*correct+0.25*retain*wrong*old_correct-gold*wrong+guard*correct).mean()
    loss=loss+.1*rank(logp[:9])+.25*F.nll_loss(clause,ct,weight=logp.new_tensor([1.,.25,1.]))
    if mode=='neutral':
        # Extra correction only for gold-neutral mistakes. Protect the binary
        # entailment boundary and correct contradiction separately.
        missed=wrong & (target==1)
        extra=F.relu(.2-margin).square()*missed
        loss=loss+.35*extra.sum()/missed.sum().clamp_min(1)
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
        loss=objective(head(*x),target,p,q,head(*z),ct,mode)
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
               source=os.environ['GITHUB_SHA'],reservation=os.environ['F97_RESERVATION'])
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
    print('F97_TRAINED',seed,mode,len(trace),info['cpu'],flush=True)


def main(root,cache,out,parent,earlier,held94,held95):
    require(len(os.environ['F97_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    natural,_,manifest=d.preflight(root,cache,held94,held95)
    require(d.hash_rows(manifest)==os.environ['F97_MANIFEST'],'preflight')
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,separators=(',',':')))
    for seed in d.SEEDS:
        backbone=frozen(root,seed)
        for mode in d.MODES:
            arm(seed,mode,backbone,natural,groups('fit'),out/(seed+'_'+mode),parent,earlier,manifest)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
