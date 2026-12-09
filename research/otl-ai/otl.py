"""Experimental causal byte transformer; runs offline on CPU."""
import argparse, hashlib, json
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file, load_file
V,C,D=256,64,48
LICENSES={'CC0-1.0','CC-BY-4.0','MIT','Apache-2.0','original-authorized'}
def validate(rows):
    seen=set(); out=[]
    for r in rows:
        s=r.get('text')
        if r.get('license') not in LICENSES or not r.get('source') or r.get('authorized') is not True or not isinstance(s,str) or not s.strip() or len(s.encode())>65536: raise ValueError('Invalid provenance or text')
        if s not in seen: out.append(s); seen.add(s)
    if not out: raise ValueError('Empty corpus')
    return out
def corpus():
    train=[f'Q: {a} + {b}?\nA: {a+b}.\n' for a in range(20) for b in range(20)]
    train += [f'Q: {a} * {b}?\nA: {a*b}.\n' for a in range(12) for b in range(12)]
    test=[f'Q: {a} + {b}?\nA: {a+b}.\n' for a in range(20,25) for b in range(8)]
    return validate([dict(text=s,source='original synthetic arithmetic v1',license='original-authorized',authorized=True) for s in train]),test
class Nano(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(V,D); self.pos=nn.Embedding(C,D)
        self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(D,4,D*4,dropout=0,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(D); self.head=nn.Linear(D,V,bias=False); self.head.weight=self.emb.weight
    def forward(self,x):
        n=x.shape[1]; h=self.emb(x)+self.pos(torch.arange(n,device=x.device)); mask=torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
        return self.head(self.norm(self.blocks(h,mask=mask,is_causal=True)))
def encode(rows): return torch.tensor(list(''.join(rows).encode()),dtype=torch.long)
def batch(data,rng):
    s=torch.stack([data[i:i+C+1] for i in torch.randint(len(data)-C,(8,),generator=rng).tolist()]); return s[:,:-1],s[:,1:]
def loss(m,x,y): return nn.functional.cross_entropy(m(x).reshape(-1,V),y.reshape(-1))
@torch.no_grad()
def evaluate(m,data):
    m.eval(); rng=torch.Generator().manual_seed(713); return sum(loss(m,*batch(data,rng)).item() for _ in range(8))/8
@torch.no_grad()
def generate(m,prompt,limit=24):
    m.eval(); ids=list(prompt.encode()); start=len(ids)
    if not ids: raise ValueError('Empty prompt')
    for _ in range(limit):
        n=int(m(torch.tensor([ids[-C:]]))[0,-1].argmax()); ids.append(n)
        if n==10: break
    return bytes(ids[start:]).decode(errors='replace').strip()
def save(m,path,quant=False):
    out={}
    for k,v in m.state_dict().items():
        v=v.detach().cpu().contiguous().clone()
        if quant and v.ndim>=2:
            s=v.abs().max().clamp(min=1e-8)/127; out[k]=(v/s).round().clamp(-127,127).to(torch.int8); out[k+'.scale']=s.clone()
        else: out[k]=v
    save_file(out,str(path))
def load(path):
    raw=load_file(str(path)); m=Nano(); m.load_state_dict({k:v.float()*raw[k+'.scale'] if k+'.scale' in raw else v for k,v in raw.items() if not k.endswith('.scale')}); return m.eval()
def train(out,steps,seed):
    if steps<1: raise ValueError('Positive steps required')
    torch.set_num_threads(1); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    tr,va=corpus(); assert not set(tr)&set(va); data,test=encode(tr),encode(va); m=Nano(); opt=torch.optim.AdamW(m.parameters(),lr=.002); rng=torch.Generator().manual_seed(seed+1)
    before=evaluate(m,test); m.train()
    for _ in range(steps):
        x,y=batch(data,rng); opt.zero_grad(); l=loss(m,x,y); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    after=evaluate(m,test); out.mkdir(parents=True,exist_ok=True); fp=out/'nano.safetensors'; q=out/'nano-int8.safetensors'; save(m,fp); save(m,q,True)
    qm=load(q); probes=[{'prompt':f'Q: {a} + {b}?\nA: ','expected':str(a+b)+'.','actual':generate(qm,f'Q: {a} + {b}?\nA: ')} for a,b in [(20,1),(21,4),(22,3),(24,7)]]
    report=dict(model='otl-nano-experimental',seed=seed,steps=steps,parameters=sum(p.numel() for p in m.parameters()),train_examples=len(tr),heldout_examples=len(va),initial_loss=before,final_loss=after,int8_loss=evaluate(qm,test),exact_match=sum(p['expected']==p['actual'] for p in probes)/len(probes),probes=probes,production_ready=False,files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [fp,q]})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('checkpoints')); p.add_argument('--steps',type=int,default=160); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); train(a.out,a.steps,a.seed)
