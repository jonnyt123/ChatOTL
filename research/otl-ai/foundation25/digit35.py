"""Full local-transition curriculum. Arithmetic labels are training-only.
Inference has a fixed decimal column loop and learned digit/state predictions.
This deliberately encodes the column arithmetic algorithm as an inductive bias.
"""
import hashlib,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

class Digit(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Embedding(10,16);self.b=nn.Embedding(10,16)
        self.op=nn.Embedding(2,8);self.c=nn.Embedding(2,8)
        self.net=nn.Sequential(nn.Linear(48,128),nn.GELU(),nn.Linear(128,128),nn.GELU())
        self.d=nn.Linear(128,10);self.next=nn.Linear(128,2)
    def forward(self,x):
        op,a,b,c=x.unbind(-1)
        h=self.net(torch.cat((self.op(op),self.a(a),self.b(b),self.c(c)),-1))
        return self.d(h),self.next(h)

def curriculum():
    rows=[]
    for op in range(2):
        for a in range(10):
            for b in range(10):
                for c in range(2):
                    v=a+b+c if op==0 else a-b-c
                    rows.append((op,a,b,c,v%10,int(v>=10) if op==0 else int(v<0)))
    assert len(rows)==400 and len({r[:4] for r in rows})==400
    return torch.tensor(rows)

@torch.no_grad()
def predict(m,rows):
    m.eval();out=[]
    for i in range(0,len(rows),512):
        batch=rows[i:i+512];n=max(max(len(str(a)),len(str(b))) for _,a,b in batch)
        da=torch.tensor([[int(c) for c in reversed(str(a).zfill(n))]+[0] for _,a,b in batch])
        db=torch.tensor([[int(c) for c in reversed(str(b).zfill(n))]+[0] for _,a,b in batch])
        op=torch.tensor([op for op,_,_ in batch]);c=torch.zeros(len(batch),dtype=torch.long);digits=[]
        for j in range(n+1):
            d,s=m(torch.stack((op,da[:,j],db[:,j],c),-1));digits.append(d.argmax(-1));c=s.argmax(-1)
        out.extend(''.join(map(str,reversed(v))).lstrip('0') or '0' for v in torch.stack(digits,1).tolist())
    return out

def evaluate(m,rows):
    cases=[]
    for (op,a,b),p in zip(rows,predict(m,rows)):
        t=str(a+b if op==0 else a-b);cases.append({'op':op,'a':a,'b':b,'answer':t,'prediction':p,'exact':p==t})
    return {'total':len(cases),'exact':sum(v['exact'] for v in cases),'cases':cases}

def tests():
    result={'two_digit_exhaustive':[(op,a,b) for op in range(2) for a in range(100) for b in range(a+1)]}
    for n in (3,4,6,9,18):
        r=random.Random(350200+n);pairs=set()
        while len(pairs)<2048:
            a=r.randrange(10**(n-1),10**n);b=r.randrange(a+1);pairs.add((a,b))
        result[f'{n}_digit']=[(op,a,b) for a,b in sorted(pairs) for op in range(2)]
    result['carry_borrow_chains']=[(op,a,b) for n in range(1,65) for a,b in ((10**n-1,1),(10**n,1),(10**n-1,10**n-1),(10**n,10**n)) for op in range(2)]
    return result

def train(m,o,data,r,steps):
    m.train();losses=[]
    for _ in range(steps):
        x=data[r.choices(range(len(data)),k=256)];o.zero_grad(set_to_none=True);d,c=m(x[:,:4]);loss=F.cross_entropy(d,x[:,4])+F.cross_entropy(c,x[:,5]);assert torch.isfinite(loss);loss.backward();o.step();losses.append(float(loss.detach()))
    return {'updates':steps,'digit_targets':256*steps,'state_targets':256*steps,'last_loss':sum(losses[-100:])/min(100,len(losses))}

def save(p,m,o,r,step):torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'sampler':r.getstate(),'step':step},p)
def restore(p):
    d=torch.load(p,weights_only=True,map_location='cpu');m=Digit();m.load_state_dict(d['model']);o=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def local(m,data):
    with torch.no_grad():d,c=m(data[:,:4]);return int(((d.argmax(-1)==data[:,4])&(c.argmax(-1)==data[:,5])).sum())
def main():
    out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.manual_seed(350191);torch.use_deterministic_algorithms(True)
    data=curriculum();m=Digit();o=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);r=random.Random(350192);stages=[]
    for i,lr in enumerate((.003,.0015,.0005),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,data,r,500);step=i*500;cp=out/f'digit-step{step}.pt';save(cp,m,o,r,step);stages.append({'step':step,'local_exact':local(m,data),'training':tr})
    x,xo,xr,_=restore(cp);y,yo,yr,_=restore(cp);train(x,xo,data,xr,8);train(y,yo,data,yr,4);tmp=out/'recovery.pt';save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,data,yr,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    fp={k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'digit-fp32.safetensors'));assert equal(fp,load_file(str(out/'digit-fp32.safetensors')))
    q={};dq={}
    for k,v in fp.items():
        if v.ndim==2:
            scale=v.abs().amax(1,keepdim=True).clamp_min(1e-8)/127;quant=(v/scale).round().clamp(-127,127).to(torch.int8);q[k+'.q']=quant;q[k+'.scale']=scale;dq[k]=quant.float()*scale
        else:q[k]=v;dq[k]=v
    save_file(q,str(out/'digit-int8.safetensors'));assert equal(q,load_file(str(out/'digit-int8.safetensors')));qm=Digit();qm.load_state_dict(dq)
    rows=tests();report={'scope':'fully supervised local digit-state table, learned transitions, fixed column execution; compound operand strings not supplied for training; not general mathematical or natural-language competence','parameters':sum(p.numel() for p in m.parameters()),'actual_updates':1500,'selected_step':1500,'supervised_local_transitions':400,'local_exact':local(m,data),'int8_local_exact':local(qm,data),'stages':stages,'final':{k:evaluate(m,v) for k,v in rows.items()},'int8':{k:evaluate(qm,v) for k,v in rows.items()},'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'config.json').write_text(json.dumps({'architecture':'Digit','input':'operation, two operand digits, learned carry or borrow','output':'digit and next state','parameters':report['parameters']},indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())))
    print('F35_DIGIT_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('final','int8')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('final','int8')}),flush=True)
if __name__=='__main__':main()
