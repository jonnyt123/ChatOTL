"""Isolated neural arithmetic control. No arithmetic or answer extraction at inference.
Structured decimal operands, not natural-language understanding. Research only.
"""
import copy,hashlib,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
BOS,EOS,PAD,ADD,SUB=10,11,12,13,14
V=15
def rows():
    groups={'train':[],'selection':[],'heldout':[],'extrapolation':[]}
    for op in ('add','sub'):
        for a in range(100):
            for b in range(a+1):
                # Canonical operand group; both operations kept together.
                bucket=int(hashlib.sha256(f'{a}:{b}'.encode()).hexdigest()[:8],16)%10
                key='extrapolation' if a>=80 else 'heldout' if bucket<2 else 'selection' if bucket==2 else 'train'
                ans=a+b if op=='add' else a-b
                groups[key].append((op,a,b,str(ans)))
    keys={k:{(v[1],v[2]) for v in rr} for k,rr in groups.items()}
    assert all(not keys[a]&keys[b] for a in keys for b in keys if a!=b)
    return groups
def input_ids(op,a,b):
    # Input formatting only; no arithmetic result derived here.
    assert op in ('add','sub') and 0<=a<100 and 0<=b<100
    return [BOS,ADD if op=='add' else SUB]+[int(c) for c in f'{a:02d}{b:02d}']
def tensors(rr):
    xx=[];yy=[];zz=[]
    for op,a,b,ans in rr:
        x=input_ids(op,a,b);z=[int(c) for c in ans]+[EOS];y=[BOS]+z[:-1]
        xx.append(x);yy.append(y+[PAD]*(4-len(y)));zz.append(z+[PAD]*(4-len(z)))
    return tuple(torch.tensor(v) for v in (xx,yy,zz))
class Numeric(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(V,64);self.position=nn.Embedding(6,64)
        self.encoder=nn.GRU(64,96,batch_first=True,bidirectional=True)
        self.init=nn.Linear(192,128)
        self.decoder=nn.GRU(64,128,batch_first=True)
        self.q=nn.Linear(128,64,bias=False);self.k=nn.Linear(192,64,bias=False)
        self.out=nn.Sequential(nn.Linear(320,128),nn.GELU(),nn.Linear(128,V))
    def encode(self,x):
        h,_=self.encoder(self.embed(x)+self.position(torch.arange(x.shape[1])))
        return h,self.init(h.mean(1)).tanh().unsqueeze(0)
    def decode(self,h,initial,y):
        z,_=self.decoder(self.embed(y),initial)
        att=(self.q(z)@self.k(h).transpose(1,2)/8).softmax(-1)
        return self.out(torch.cat((z,att@h),-1))
    def forward(self,x,y):
        return self.decode(*self.encode(x),y)
@torch.no_grad()
def evaluate(m,rr):
    m.eval();results=[]
    for i in range(0,len(rr),128):
        batch=rr[i:i+128];x,_,_=tensors(batch);h,initial=m.encode(x)
        y=torch.full((len(batch),1),BOS,dtype=torch.long);finished=torch.zeros(len(batch),dtype=torch.bool);out=[[] for _ in batch]
        for _ in range(4):
            z=m.decode(h,initial,y)[:,-1];z[:,[BOS,PAD,ADD,SUB]]=-torch.inf;k=z.argmax(-1)
            for j,v in enumerate(k.tolist()):
                if finished[j]:continue
                if v==EOS:finished[j]=True
                else:out[j].append(str(v))
            y=torch.cat((y,k[:,None]),1)
        for j,(op,a,b,ans) in enumerate(batch):
            pred=''.join(out[j]);results.append({'op':op,'a':a,'b':b,'answer':ans,'prediction':pred,'eos':bool(finished[j]),'exact':bool(finished[j]) and pred==ans})
    return {'total':len(results),'exact':sum(v['exact'] for v in results),'eos':sum(v['eos'] for v in results),'by_operation':{op:{'total':sum(v['op']==op for v in results),'exact':sum(v['op']==op and v['exact'] for v in results)} for op in ('add','sub')},'cases':results}
def train(m,o,rr,r,steps):
    m.train();targets=0;losses=[]
    for i in range(steps):
        x,y,z=tensors(r.choices(rr,k=64));o.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x,y).reshape(-1,V),z.reshape(-1),ignore_index=PAD)
        assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        targets+=int((z!=PAD).sum());losses.append(float(loss.detach()))
        if (i+1)%500==0:print('F34_NUMERIC_TRAIN',i+1,sum(losses[-500:])/500,flush=True)
    return {'updates':steps,'examples':steps*64,'target_exposures':targets,'last_loss':sum(losses[-min(500,len(losses)):])/min(500,len(losses))}
def save(path,m,o,r,step):
    torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'sampler':r.getstate(),'step':step},path)
def restore(path):
    d=torch.load(path,map_location='cpu',weights_only=True);m=Numeric();m.load_state_dict(d['model']);o=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def main():
    out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(340091);torch.use_deterministic_algorithms(True)
    data=rows();m=Numeric();o=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False);r=random.Random(340092)
    baseline=evaluate(m,data['heldout']);stages=[]
    for i,lr in enumerate((.001,.0005,.0002),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,data['train'],r,2000);step=i*2000;cp=out/f'numeric-step{step}.pt';save(cp,m,o,r,step)
        sel=evaluate(m,data['selection']);stages.append({'step':step,'training':tr,'selection_exact':sel['exact'],'selection_total':sel['total'],'checkpoint':cp.name})
    best=max(stages,key=lambda v:(v['selection_exact'],v['step']));cp=out/best['checkpoint'];m,o,r,step=restore(cp)
    x,xo,xr,_=restore(cp);y,yo,yr,_=restore(cp);train(x,xo,data['train'],xr,8);train(y,yo,data['train'],yr,4);tmp=out/'recovery.pt';save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,data['train'],yr,4);tmp.unlink()
    assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    fp={k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'numeric-fp32.safetensors'));assert equal(fp,load_file(str(out/'numeric-fp32.safetensors')))
    q={};dq={}
    for k,v in fp.items():
        if v.ndim==2:
            scale=v.abs().amax(1,keepdim=True).clamp_min(1e-8)/127;quant=(v/scale).round().clamp(-127,127).to(torch.int8)
            q[k+'.q']=quant;q[k+'.scale']=scale;dq[k]=quant.float()*scale
        else:q[k]=v;dq[k]=v
    save_file(q,str(out/'numeric-int8.safetensors'));assert equal(q,load_file(str(out/'numeric-int8.safetensors')))
    qm=Numeric();qm.load_state_dict(dq)
    report={'architecture':'structured decimal GRU encoder-decoder attention','scope':'learned nonnegative addition and subtraction on canonical operand pairs; no natural language or production integration; inference uses neural autoregressive decoding only','parameters':sum(p.numel() for p in m.parameters()),'actual_updates':6000,'selected_step':step,'split_counts':{k:len(v) for k,v in data.items()},'operand_groups_disjoint':True,'stages':stages,'baseline':baseline,'final':{k:evaluate(m,data[k]) for k in ('heldout','extrapolation')},'stored_int8_dequantized':{k:evaluate(qm,data[k]) for k in ('heldout','extrapolation')},'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'config.json').write_text(json.dumps({'vocab':V,'embedding':64,'encoder_hidden':96,'decoder_hidden':128,'input':'BOS,operation,2 digits per operand','output':'decimal digits then EOS','training_operands_max':79},indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())))
    print('F34_NUMERIC_RESULT',json.dumps({k:({n:{a:b for a,b in v.items() if a!='cases'} for n,v in d.items()} if k in ('final','stored_int8_dequantized') else {a:b for a,b in d.items() if a!='cases'} if k=='baseline' else d) for k,d in report.items()}),flush=True)
if __name__=='__main__':main()
