"""F99 frozen F93 plus bounded class-routed residual; only sidecar weights train."""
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
import plan99 as d
from panel91 import groups

INPUT=150
class Residual(nn.Module):
    def __init__(self,mode):
        super().__init__()
        require(mode in d.MODES,'sidecar mode')
        self.mode=mode
        self.experts=nn.ModuleList(nn.Sequential(nn.Linear(INPUT,32),nn.GELU(),nn.Linear(32,3)) for _ in range(3))
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)

    def forward(self,base,z,features,mask,parent):
        valid=mask.unsqueeze(-1)
        avg=(features*valid).sum(1)/valid.sum(1).clamp_min(1)
        x=torch.cat((z,base,parent,avg.reshape(len(z),-1)),1)
        require(x.size(1)==INPUT,'feature dimension')
        proposals=torch.stack([expert(x) for expert in self.experts],1)
        if self.mode=='control':
            delta=proposals.mean(1)
        else:
            route=parent.argmax(1)
            delta=proposals[torch.arange(len(z),device=z.device),route]
        top=parent.topk(2,dim=1).values
        gate=(1-(top[:,0]-top[:,1])/2).clamp(0,1)[:,None]
        correction=.75*torch.tanh(delta)*gate
        corrected=F.log_softmax(parent+correction,dim=1)
        return torch.where(gate==0,parent,corrected)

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
    return head,torch.optim.AdamW(head.parameters(),lr=d.LR,foreach=False,fused=False)

def objective(logp,target,parent,clause,clause_teacher):
    correct=parent.argmax(1)==target
    gold=logp.gather(1,target[:,None]).squeeze(1)
    mask=F.one_hot(target,3).bool()
    margin=gold-logp.masked_fill(mask,-1e4).amax(1)
    retain=F.kl_div(logp,parent.exp(),reduction='none').sum(1).clamp_min(0)
    pm=parent.gather(1,target[:,None]).squeeze(1)-parent.masked_fill(mask,-1e4).amax(1)
    guard=F.relu(pm.clamp(0,2)-margin).square()
    terms=[]
    for y in range(3):
        good=(target==y)&correct
        bad=(target==y)&~correct
        terms.append(3*(retain*good).sum()/good.sum().clamp_min(1)
                     +2*(guard*good).sum()/good.sum().clamp_min(1)
                     +(-gold*bad).sum()/bad.sum().clamp_min(1))
    return torch.stack(terms).mean()+2*F.kl_div(clause,clause_teacher.exp(),reduction='batchmean').clamp_min(0)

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
        loss=objective(head(*x,q),target,q,head(*z,clause_teacher),clause_teacher)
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
               source=os.environ['GITHUB_SHA'],reservation=os.environ['F99_RESERVATION'])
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
    require(trace==plan+plan[cut:] and len(opt.state)==12,'ledger')
    require(all(p.grad is None for m in (backbone,role) for p in m.parameters()),'frozen teachers')
    require(equal(before,role.state_dict()),'immutable F93 parent')
    info=dict(effective_lr=d.LR,scope=scope,primary=d.STEPS,replay=d.REPLAY,positions=len(trace)*7168,
              losses=first+last+replay,cpu=time.process_time()-start,recovery=True,
              parameters=sum(p.numel() for p in head.parameters()),promotion=False)
    (out/'ledger.json').write_text(json.dumps(info,sort_keys=True,allow_nan=False))
    print('F99_TRAINED',seed,mode,len(trace),info['cpu'],flush=True)


def main(root,cache,out,parent,earlier,held94,held95):
    require(len(os.environ['F99_RESERVATION'])==40 and os.environ['GITHUB_RUN_ATTEMPT']=='1','claim')
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    setup('portable')
    natural,_,manifest=d.preflight(root,cache,held94,held95)
    require(d.hash_rows(manifest)==os.environ['F99_MANIFEST'],'preflight')
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,separators=(',',':')))
    for seed in d.SEEDS:
        backbone=frozen(root,seed)
        for mode in d.MODES:
            arm(seed,mode,backbone,natural,groups('fit'),out/(seed+'_'+mode),parent,earlier,manifest)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
