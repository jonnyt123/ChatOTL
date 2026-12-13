"""Learned digit transition arithmetic, research-only.
The inference loop only formats operands, applies neural transitions and formats
predicted digits. Carry/borrow labels are computed exclusively during training.
"""
import argparse, hashlib, json, random, pathlib, time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

class DigitTransition(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Embedding(10,16); self.b=nn.Embedding(10,16)
        self.op=nn.Embedding(2,8); self.state=nn.Embedding(2,8)
        self.net=nn.Sequential(nn.Linear(48,128),nn.GELU(),nn.Linear(128,128),nn.GELU())
        self.digit=nn.Linear(128,10);self.carry=nn.Linear(128,2)
    def forward(self,x):
        op,a,b,c=x.unbind(-1)
        h=self.net(torch.cat((self.op(op),self.a(a),self.b(b),self.state(c)),dim=-1))
        return self.digit(h),self.carry(h)

def split(a,b):
    bucket=int(hashlib.sha256(f'{a}:{b}'.encode()).hexdigest()[:8],16)%10
    return 'extrapolation' if a>=80 else 'heldout' if bucket<2 else 'selection' if bucket==2 else 'train'

def examples():
    groups={k:[] for k in ('train','selection','heldout','extrapolation')}
    for a in range(100):
        for b in range(a+1):
            for op in range(2):groups[split(a,b)].append((op,a,b))
    return groups

def labels(rows):
    data=[]
    for op,a,b in rows:
        c=0
        for da,db in zip(reversed(f'{a:02d}'),reversed(f'{b:02d}')):
            a0,b0=int(da),int(db)
            v=a0+b0+c if op==0 else a0-b0-c
            nc=int(v>=10) if op==0 else int(v<0)
            data.append((op,a0,b0,c,v%10,nc));c=nc
        # An extra zero column emits the final carry; subtraction inputs are nonnegative.
        data.append((op,0,0,c,c if op==0 else 0,0))
    return torch.tensor(data,dtype=torch.long)

@torch.no_grad()
def predict(m,rows):
    m.eval();out=[]
    for i in range(0,len(rows),512):
        batch=rows[i:i+512];n=max(max(len(str(a)),len(str(b))) for _,a,b in batch)
        da=torch.tensor([[int(c) for c in reversed(str(a).zfill(n))]+[0] for _,a,b in batch]);db=torch.tensor([[int(c) for c in reversed(str(b).zfill(n))]+[0] for _,a,b in batch])
        op=torch.tensor([op for op,_,_ in batch]);carry=torch.zeros(len(batch),dtype=torch.long);digits=[]
        for j in range(n+1):
            z,c=m(torch.stack((op,da[:,j],db[:,j],carry),-1));digits.append(z.argmax(-1));carry=c.argmax(-1)
        pred=torch.stack(digits,1).tolist()
        out.extend((''.join(map(str,reversed(v))).lstrip('0') or '0') for v in pred)
    return out

def evaluate(m,rows):
    pred=predict(m,rows);cases=[]
    for (op,a,b),p in zip(rows,pred):
        target=str(a+b if op==0 else a-b)
        cases.append({'op':op,'a':a,'b':b,'answer':target,'prediction':p,'exact':target==p})
    return {'total':len(cases),'exact':sum(c['exact'] for c in cases),'by_operation':{str(op):{'total':sum(c['op']==op for c in cases),'exact':sum(c['op']==op and c['exact'] for c in cases)} for op in range(2)},'cases':cases}

def novel(length,seed,n=1024):
    rng=random.Random(seed);seen=set();rows=[]
    while len(rows)<n:
        a=rng.randrange(10**(length-1),10**length);b=rng.randrange(a+1)
        if (a,b) in seen:continue
        seen.add((a,b));rows.extend([(0,a,b),(1,a,b)])
    return rows

def train(m,o,data,r,steps):
    m.train();losses=[]
    for _ in range(steps):
        batch=data[torch.tensor(r.choices(range(len(data)),k=256))];o.zero_grad(set_to_none=True)
        d,c=m(batch[:,:4]);loss=F.cross_entropy(d,batch[:,4])+F.cross_entropy(c,batch[:,5]);assert torch.isfinite(loss)
        loss.backward();o.step();losses.append(float(loss.detach()))
    return {'updates':steps,'digit_targets':steps*256,'state_targets':steps*256,'last_loss':sum(losses[-min(100,len(losses)):])/min(100,len(losses))}

def save(p,m,o,r,step):torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'sampler':r.getstate(),'step':step},p)
def restore(p):
    d=torch.load(p,weights_only=True,map_location='cpu');m=DigitTransition();m.load_state_dict(d['model']);o=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=pathlib.Path);args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(350091);torch.use_deterministic_algorithms(True)
    groups=examples();data=labels(groups['train']);unique=torch.unique(data,dim=0)
    keys={k:{(a,b) for _,a,b in rr} for k,rr in groups.items()};assert all(not keys[k]&keys[j] for k in keys for j in keys if k!=j)
    # Confirm no contradictory targets for the same digit/state input.
    assert len(torch.unique(unique[:,:4],dim=0))==len(unique)
    m=DigitTransition();o=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);r=random.Random(350092)
    stages=[];base=evaluate(m,groups['heldout']);start=time.monotonic()
    for i,lr in enumerate((.003,.0015,.0005),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,data,r,500);step=i*500;cp=out/f'numeric-step{step}.pt';save(cp,m,o,r,step)
        sel=evaluate(m,groups['selection']);stages.append({'step':step,'selection_exact':sel['exact'],'selection_total':sel['total'],'training':tr,'checkpoint':cp.name});print(stages[-1],flush=True)
    best=max(stages,key=lambda v:(v['selection_exact'],v['step']));cp=out/best['checkpoint'];m,o,r,step=restore(cp)
    x,xo,xr,_=restore(cp);y,yo,yr,_=restore(cp);train(x,xo,data,xr,8);train(y,yo,data,yr,4);tmp=out/'recovery.pt';save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,data,yr,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    fp={k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'numeric-fp32.safetensors'));assert equal(fp,load_file(str(out/'numeric-fp32.safetensors')))
    q={};dq={}
    for k,v in fp.items():
        if v.ndim==2:
            scale=v.abs().amax(1,keepdim=True).clamp_min(1e-8)/127;quant=(v/scale).round().clamp(-127,127).to(torch.int8)
            q[k+'.q']=quant;q[k+'.scale']=scale;dq[k]=quant.float()*scale
        else:q[k]=v;dq[k]=v
    save_file(q,str(out/'numeric-int8.safetensors'));assert equal(q,load_file(str(out/'numeric-int8.safetensors')))
    qm=DigitTransition();qm.load_state_dict(dq)
    tests={k:groups[k] for k in ('heldout','extrapolation')};tests.update({f'{n}_digit':novel(n,350100+n) for n in (3,4,6,9)})
    report={'scope':'learned local digit and carry/borrow transitions with fixed position-independent execution loop; labels include digit and carry supervision, not general language reasoning','parameters':sum(p.numel() for p in m.parameters()),'actual_updates':1500,'selected_step':step,'training_operand_pairs':len(groups['train'])//2,'unique_supervised_transitions':len(unique),'split_counts':{k:len(v) for k,v in groups.items()},'stages':stages,'baseline':base,'final':{k:evaluate(m,v) for k,v in tests.items()},'int8':{k:evaluate(qm,v) for k,v in tests.items()},'recovery_bit_exact':True,'torch_version':torch.__version__,'elapsed_seconds':time.monotonic()-start,'promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'config.json').write_text(json.dumps({'architecture':'DigitTransition','input':'op,operand digits,learned carry/borrow','output':'predicted digit and next carry/borrow','training_range_max':79,'parameters':report['parameters']},indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())))
    print(json.dumps({k:v for k,v in report.items() if k not in ('baseline','final','int8')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('final','int8')}),flush=True)
if __name__=='__main__':main()
