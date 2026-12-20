"""F102 frozen F93 with learned error-confidence and conservative pair swap."""
from copy import deepcopy
import json,os,resource,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from model import require,equal
from neural84 import encode,frozen,Adapter
from train98 import WEIGHTS
from train87 import setup,snapshot
import plan102 as d
from panel91 import groups

INPUT=150
class Residual(nn.Module):
    def __init__(self,mode):
        super().__init__()
        require(mode in d.MODES,'sidecar mode')
        self.mode=mode
        self.pair=nn.Sequential(nn.Linear(INPUT,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.constant_(self.pair[-1].bias,d.threshold(mode)-1.0)

    def confidence(self,base,z,features,mask,parent):
        valid=mask.unsqueeze(-1)
        avg=(features*valid).sum(1)/valid.sum(1).clamp_min(1)
        x=torch.cat((z,base,parent,avg.reshape(len(z),-1)),1)
        require(x.size(1)==INPUT,'feature dimension')
        return self.pair(x).squeeze(1)

    def forward(self,base,z,features,mask,parent):
        logit=self.confidence(base,z,features,mask,parent)
        corrected=parent[:,[0,2,1]]
        active=eligible(parent)&(logit>=d.threshold(self.mode))&(corrected.argmax(1)!=0)&(corrected.argmax(1)!=parent.argmax(1))
        return torch.where(active[:,None],corrected,parent)

def eligible(parent):
    return (parent.argmax(1)!=0)&((parent[:,1]-parent[:,2]).abs()<=2)&(parent[:,1]!=parent[:,2])

def flip_targets(parent,target):
    return eligible(parent)&(target!=0)&(parent.argmax(1)!=target)

class Composite(nn.Module):
    def __init__(self,parent,sidecar):
        super().__init__()
        self.parent=parent
        self.sidecar=sidecar
    def forward(self,*x):
        p=self.parent(*x)
        return self.sidecar(*x,p)

def parent_model(seed,parent):
    import hashlib
    path=parent/(seed+'_control')/'weights.safetensors'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==WEIGHTS[seed],'F93 weights')
    head=Adapter()
    head.load_state_dict(load_file(str(path)),strict=True)
    return head.eval().requires_grad_(False)

def init(seed,mode):
    torch.manual_seed(d.SEEDS[seed])
    head=Residual(mode)
    return head,torch.optim.AdamW(head.parameters(),lr=d.LR,weight_decay=0.0,foreach=False,fused=False)

def objective(logit,target,parent,clause,clause_teacher,mode):
    active=eligible(parent)
    fix=flip_targets(parent,target)
    predicted=parent.argmax(1)
    weight=1. if mode=='control' else 2.
    terms=[]
    for y in (1,2):
        pos=(predicted==y)&fix
        neg=(predicted==y)&active&~fix
        terms.append((F.softplus(-logit)*pos).sum()/pos.sum().clamp_min(1)
                    +weight*(F.softplus(logit)*neg).sum()/neg.sum().clamp_min(1))
    clause_active=eligible(clause_teacher)
    return torch.stack(terms).mean()+.25*(F.softplus(clause)*clause_active).sum()/clause_active.sum().clamp_min(1)

def install(head,opt,step):
    require(opt.param_groups[0]['lr']==d.LR and 1<=step<=d.STEPS,'effective rate and step')
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()),'gradient')
    torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    require(all(opt.state[p]['step'].item()==step and torch.isfinite(p).all() for p in head.parameters()),'optimizer state')

def advance(head,opt,backbone,role,natural,fit,plan,start,end,trace,mode):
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
        require(target.tolist()==[0,1,2]*5+[1],'matched labels')
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            q=role(*x)
            clause_teacher=role(*z)
        loss=objective(head.confidence(*x,q),target,q,head.confidence(*z,clause_teacher),clause_teacher,mode)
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
               source=os.environ['GITHUB_SHA'],reservation=os.environ['F102_RESERVATION'])
    out.mkdir()
    head,opt=init(seed,mode)
    role=parent_model(seed,parent)
    before={k:v.clone() for k,v in role.state_dict().items()}
    args=(backbone,role,natural,fit,plan)
    trace=[]
    cut=d.STEPS-d.REPLAY
    first=advance(head,opt,*args,0,cut,trace,mode)
    torch.save(snapshot(head,opt,cut,scope),out/'resume.pt')
    last=advance(head,opt,*args,cut,d.STEPS,trace,mode)
    final=snapshot(head,opt,d.STEPS,scope)
    torch.save(final,out/'final.pt')
    save_file(head.state_dict(),str(out/'weights.safetensors'))
    require(equal(load_file(str(out/'weights.safetensors')),head.state_dict()),'weight parity')
    resumed,other=init(seed,mode)
    saved=torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
    require(saved['scope']==scope and saved['step']==cut,'recovery scope')
    resumed.load_state_dict(saved['model'])
    other.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['rng'])
    replay=advance(resumed,other,*args,cut,d.STEPS,trace,mode)
    require(last==replay and equal(final,snapshot(resumed,other,d.STEPS,scope)),'exact recovery')
    require(trace==plan+plan[cut:] and len(opt.state)==4,'ledger')
    require(all(p.grad is None for m in (backbone,role) for p in m.parameters()),'frozen teachers')
    require(equal(before,role.state_dict()),'immutable F93 parent')
    info=dict(effective_lr=d.LR,scope=scope,primary=d.STEPS,replay=d.REPLAY,positions=len(trace)*7168,
              losses=first+last+replay,cpu=time.process_time()-start,recovery=True,
              parameters=sum(p.numel() for p in head.parameters()),promotion=False)
    (out/'ledger.json').write_text(json.dumps(info,sort_keys=True,allow_nan=False))
    print('F102_TRAINED',seed,mode,len(trace),info['cpu'],flush=True)


def main(root,cache,out,parent,earlier,held94,held95,held101):
    require(len(os.environ['F101_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    natural,_,manifest=d.preflight(root,cache,held94,held95,held101)
    require(d.hash_rows(manifest)==os.environ['F102_MANIFEST'],'preflight')
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,separators=(',',':')))
    for seed in d.SEEDS:
        backbone=frozen(root,seed)
        for mode in d.MODES:
            arm(seed,mode,backbone,natural,groups('fit'),out/(seed+'_'+mode),parent,earlier,manifest)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

