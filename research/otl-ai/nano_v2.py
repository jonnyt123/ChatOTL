"""Offline configurable causal transformer and resumable training."""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file, load_file
PAD,BOS,EOS,V=256,257,258,259

def corpus():
    rows=[]
    def add(t,p,a): rows.append(dict(task=t,prompt=p,answer=a,source='OTL synthetic v2',license='CC0-1.0',authorized=True))
    for a in range(40):
        for b in range(20):
            add('addition',f'{a}+{b}=',str(a+b)); add('comparison',f'max {a},{b}:',str(max(a,b)))
        add('parity',f'parity {a}:','even' if a%2==0 else 'odd')
    for i in range(300):
        s=f'{i:03d}'; add('reverse',f'reverse {s}:',s[::-1]); add('copy',f'copy {s}:',s)
    return rows

def sha(b): return hashlib.sha256(b).hexdigest()
def split(rows,context=64):
    tr=[]; te=[]; seen=set()
    for r in rows:
        if r.get('authorized') is not True or r.get('license') not in {'CC0-1.0','CC-BY-4.0','MIT','Apache-2.0','original-authorized'} or not isinstance(r.get('source'),str) or not r['source'].strip(): raise ValueError('Missing provenance')
        p,a,t=(r.get(k) for k in ('prompt','answer','task'))
        if not all(isinstance(x,str) and x.strip() for x in (p,a,t)) or p in seen or len((p+a).encode())+2>context: raise ValueError('Invalid or duplicate record')
        seen.add(p); (te if int(sha(p.encode())[:8],16)%10==0 else tr).append(r)
    if not tr or not te: raise ValueError('Empty split')
    return tr,te
class Model(nn.Module):
    def __init__(self,width=64,layers=2,context=64):
        super().__init__()
        if width not in (32,64,128,256) or not 1<=layers<=8 or not 32<=context<=256: raise ValueError('Invalid configuration')
        self.context=context; self.emb=nn.Embedding(V,width); self.pos=nn.Embedding(context,width)
        self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*4,dropout=0,batch_first=True,norm_first=True),layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width); self.head=nn.Linear(width,V,bias=False); self.head.weight=self.emb.weight
        nn.init.normal_(self.emb.weight,std=.02); nn.init.normal_(self.pos.weight,std=.02)
    def forward(self,x):
        n=x.shape[1]; h=self.emb(x)+self.pos(torch.arange(n,device=x.device)); mask=torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
        return self.head(self.norm(self.blocks(h,mask=mask,is_causal=True)))
def batch(rows):
    seq=[[BOS]+list((r['prompt']+r['answer']).encode())+[EOS] for r in rows]; n=max(map(len,seq)); x=torch.tensor([s+[PAD]*(n-len(s)) for s in seq]); return x[:,:-1],x[:,1:]
def loss(m,x,y,reduction='mean'): return nn.functional.cross_entropy(m(x).reshape(-1,V),y.reshape(-1),ignore_index=PAD,reduction=reduction)
@torch.no_grad()
def evaluate(m,rows):
    m.eval(); total=count=0
    for i in range(0,len(rows),32):
        x,y=batch(rows[i:i+32]); total+=loss(m,x,y,'sum').item(); count+=int((y!=PAD).sum())
    return total/count
@torch.no_grad()
def generate(m,prompt):
    m.eval(); ids=[BOS]+list(prompt.encode()); out=[]
    if len(ids)>=m.context: raise ValueError('Prompt too long')
    for _ in range(min(32,m.context-len(ids))):
        logits=m(torch.tensor([ids]))[0,-1]; logits[PAD:BOS+1]=-float('inf'); n=int(logits.argmax())
        if n==EOS: break
        ids.append(n); out.append(n)
    return bytes(out).decode(errors='replace')
def benchmark(m,rows):
    results={}
    for r in rows:
        k=results.setdefault(r['task'],{'correct':0,'total':0}); k['total']+=1; k['correct']+=int(generate(m,r['prompt'])==r['answer'])
    return results

def export(m,path,quant=False):
    state={}
    for k,v in m.state_dict().items():
        v=v.detach().cpu().contiguous().clone()
        if quant and v.ndim>=2:
            s=v.abs().max().clamp(min=1e-8)/127; state[k]=(v/s).round().clamp(-127,127).to(torch.int8); state[k+'.scale']=s.clone()
        else: state[k]=v
    save_file(state,str(path))
def load(path,config):
    raw=load_file(str(path)); m=Model(**config); m.load_state_dict({k:v.float()*raw[k+'.scale'] if k+'.scale' in raw else v for k,v in raw.items() if not k.endswith('.scale')}); return m.eval()
def train(out,config,steps,seed=42,resume=False,rows=None):
    if steps<1: raise ValueError('Positive target steps required')
    torch.set_num_threads(1); torch.manual_seed(seed); torch.use_deterministic_algorithms(True); rng=random.Random(seed)
    rows=corpus() if rows is None else rows; tr,te=split(rows,config['context']); fingerprint=sha(json.dumps(rows,sort_keys=True).encode()); m=Model(**config); opt=torch.optim.AdamW(m.parameters(),lr=.001); initial=evaluate(m,te); start=0
    out.mkdir(parents=True,exist_ok=True); state=out/'resume.pt'
    if resume:
        old=torch.load(state,map_location='cpu',weights_only=True)
        if (old['config'],old['dataset'],old['seed'])!=(config,fingerprint,seed) or old['step']>steps: raise ValueError('Incompatible resume')
        m.load_state_dict(old['model']); opt.load_state_dict(old['optimizer']); rng.setstate(old['rng']); start=old['step']; initial=old['initial']
    elif state.exists(): raise FileExistsError('Use --resume or a new output directory')
    m.train()
    for step in range(start,steps):
        opt.zero_grad(); l=loss(m,*batch(rng.choices(tr,k=32))); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        if (step+1)%100==0 or step+1==steps:
            tmp=out/'resume.tmp'; torch.save(dict(config=config,dataset=fingerprint,seed=seed,step=step+1,initial=initial,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate()),tmp); tmp.replace(state)
    fp=out/'nano-v2.safetensors'; q=out/'nano-v2-int8.safetensors'; export(m,fp); export(m,q,True); qm=load(q,config)
    report=dict(model='otl-nano-v2-experimental',config=config,seed=seed,steps=steps,resumed_from=start,parameters=sum(p.numel() for p in m.parameters()),dataset_sha256=fingerprint,train_examples=len(tr),heldout_examples=len(te),initial_loss=initial,final_loss=evaluate(m,te),int8_loss=evaluate(qm,te),benchmark=benchmark(m,te),int8_benchmark=benchmark(qm,te),production_ready=False,files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p.read_bytes())) for p in (fp,q)})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n'); return report
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--width',type=int,default=64); p.add_argument('--layers',type=int,default=2); p.add_argument('--context',type=int,default=64); p.add_argument('--steps',type=int,default=400); p.add_argument('--seed',type=int,default=42); p.add_argument('--resume',action='store_true'); p.add_argument('--dataset',type=Path); a=p.parse_args(); rows=[json.loads(l) for l in a.dataset.read_text().splitlines() if l.strip()] if a.dataset else None; print(json.dumps(train(a.out,dict(width=a.width,layers=a.layers,context=a.context),a.steps,a.seed,a.resume,rows),indent=2))
