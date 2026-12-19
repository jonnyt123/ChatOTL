"""F93 continuation with label-conditional binary retention and matched clause supervision."""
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
import plan93 as d
from panel91 import groups

WEIGHTS={'a':'0f15da1ab782c9c5101d22f057ad3d1be069ee179ad198faa7d340f9e4392ba6',
         'b':'6c478229b01063ff5ef4a30a2a1b211fc69c879282d682b833b709b7b4dcf8e7'}


def init(seed,parent):
    import hashlib
    path=parent/(seed+'_clause')/'weights.safetensors'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==WEIGHTS[seed],'F92 weights')
    torch.manual_seed(d.SEEDS[seed])
    head=Adapter()
    head.load_state_dict(load_file(str(path)),strict=True)
    return head,torch.optim.AdamW(head.parameters(),lr=.00085,foreach=False)


def rank(z):
    z=z.reshape(-1,3,3)
    diag=z.diagonal(dim1=1,dim2=2)
    mask=~torch.eye(3,dtype=torch.bool,device=z.device)
    return F.relu(.3+z-diag[:,None,:])[:,mask].mean()


def binary_margin(logp,labels):
    delta=logp[:,0]-torch.logsumexp(logp[:,1:],dim=1)
    return torch.where(labels==0,delta,-delta)


def objective(logp,target,old,role,clause,ct,mode):
    require(mode in d.MODES and target[:9].tolist()==[0,1,2]*3 and
            target[-5:].tolist()==[0,0,0,1,2],'matched labels')
    full=F.nll_loss(logp,target)+.5*rank(logp[:9])
    history=F.kl_div(logp[6:],old[6:].exp(),reduction='batchmean')
    retain=F.kl_div(logp[:6],role[:6].exp(),reduction='batchmean')
    require(ct.numel()==12 and ct.tolist().count(1)==8,'clause labels')
    loss=full+history+.5*retain+F.nll_loss(clause,ct,weight=logp.new_tensor([1.,.25,1.]))
    if mode=='conditional':
        y=target[-5:]
        margin=binary_margin(logp[-5:],y)
        floor=torch.maximum(binary_margin(old[-5:],y),binary_margin(role[-5:],y)).clamp(0,2)
        # Keep equally weighted entailment and non-entailment errors.
        # Preserve positive confidence from the stronger correctly oriented teacher.
        binary=F.softplus(-margin)
        guard=F.relu(floor-margin).square()
        loss=loss+.75*(binary[:3].mean()+binary[3:].mean())/2+.25*(guard[:3].mean()+guard[3:].mean())/2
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
               source=os.environ['GITHUB_SHA'],reservation=os.environ['F93_RESERVATION'])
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
    print('F93_TRAINED',seed,mode,len(trace),info['cpu'],flush=True)


def main(root,cache,out,parent,earlier):
    require(len(os.environ['F93_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    natural,_,manifest=d.preflight(root,cache)
    require(d.hash_rows(manifest)==os.environ['F93_MANIFEST'],'preflight')
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,separators=(',',':')))
    for seed in d.SEEDS:
        backbone=frozen(root,seed)
        for mode in d.MODES:
            arm(seed,mode,backbone,natural,groups('fit'),out/(seed+'_'+mode),parent,earlier,manifest)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
