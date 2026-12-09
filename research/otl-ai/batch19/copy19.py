"""Research-only autoregressive pointer-generator over synthetic records."""
import argparse, hashlib, json, random,time
from pathlib import Path
import torch,numpy as np
from torch import nn
from safetensors.torch import load_file
import generator18 as old
ROOT=Path(__file__).parent; V=len(old.VOCAB); ID=old.stoi
FINGER=hashlib.sha256(json.dumps([old.TRAIN,old.VOCAB,'pointer19']).encode()).hexdigest()
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(V,48,padding_idx=0);self.enc=nn.GRU(48,64,batch_first=True,bidirectional=True);self.dec=nn.GRU(48,128,batch_first=True);self.q=nn.Linear(128,128);self.k=nn.Linear(128,128);self.head=nn.Linear(256,V);self.gate=nn.Linear(256,1)
 def forward(self,s,d):
  z,_=self.enc(self.emb(s));h,_=self.dec(self.emb(d));a=(self.q(h)@self.k(z).transpose(1,2)/128**.5).masked_fill(s[:,None,:]==0,-1e9).softmax(-1);f=torch.cat([h,a@z],-1);p=self.head(f).softmax(-1);g=self.gate(f).sigmoid();c=torch.zeros_like(p).scatter_add(2,s[:,None,:].expand(-1,d.shape[1],-1),a);return (g*p+(1-g)*c).clamp_min(1e-9).log()
def setup():
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(1901);m=Model();return m,torch.optim.AdamW(m.parameters(),lr=.004)
def pad(rows):
 n=max(map(len,rows));return torch.tensor([r+[0]*(n-len(r)) for r in rows])
def batch(step):
 rng=random.Random(1902+step);rows=[old.TRAIN[rng.randrange(len(old.TRAIN))] for _ in range(32)];s=pad([[ID[t] for t in p.split()] for p,a,_,_ in rows]);y=pad([[ID[t] for t in a.split()] for p,a,_,_ in rows]);return s,torch.cat([torch.full((len(rows),1),ID['<bos>']),y[:,:-1]],1),y
def save(out,m,opt,step):
 state={f'model.{k}':v for k,v in m.state_dict().items()};state.update(step=torch.tensor([step]),fingerprint=torch.tensor(list(FINGER.encode()),dtype=torch.uint8))
 for name,p in m.named_parameters():
  for k,v in opt.state[p].items():state[f'optim.{name}.{k}']=v
 old.atomic(out/'copy-state.safetensors',state);d=m.state_dict();old.atomic(out/'copy-fp32.safetensors',d);q={}
 for k,v in d.items():
  if v.ndim>1:
   scale=v.abs().amax().clamp_min(1e-8)/127;q[k]=torch.round(v/scale).clamp(-127,127).to(torch.int8);q[k+'.scale']=scale.reshape(1)
  else:q[k]=v
 old.atomic(out/'copy-int8.safetensors',q)
def train(out,steps,resume=False):
 m,opt=setup();start=0
 if resume:
  d=load_file(str(out/'copy-state.safetensors'))
  if bytes(d['fingerprint'].tolist()).decode()!=FINGER:raise ValueError('checkpoint mismatch')
  m.load_state_dict({k[6:]:v for k,v in d.items() if k.startswith('model.')});start=int(d['step'][0])
  for name,p in m.named_parameters():opt.state[p]={k:d[f'optim.{name}.{k}'] for k in ('step','exp_avg','exp_avg_sq')}
 if not 0<=start<=steps<=2000:raise ValueError('invalid steps')
 for step in range(start,steps):
  s,d,y=batch(step);opt.zero_grad(set_to_none=True);loss=nn.functional.nll_loss(m(s,d).reshape(-1,V),y.reshape(-1),ignore_index=0);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  if (step+1)%50==0:print(step+1,float(loss.detach()),flush=True)
 save(out,m,opt,steps)
def load(path):
 m,_=setup();d=load_file(str(path));m.load_state_dict({k:v.float()*d[k+'.scale'] if k+'.scale' in d else v for k,v in d.items() if not k.endswith('.scale')});return m.eval()
@torch.inference_mode()
def generate(m,prompt):
 s=torch.tensor([[ID[t] for t in prompt.split()]]);d=torch.tensor([[ID['<bos>']]]);out=[]
 for _ in range(20):
  t=int(m(s,d)[0,-1].argmax());out.append(old.VOCAB[t]);d=torch.cat([d,torch.tensor([[t]])],1)
  if old.VOCAB[t]=='<eos>':break
 return ' '.join(out)
def challenge():
 rng=random.Random(1909);out=[]
 for p,a,f,v in old.cases(True,120,1910):
  prefix,question=p.split(' ; question : ');name=rng.choice([n for n in old.NAMES if n not in prefix.split()]);extra=f'{name} location {rng.choice(old.VALUES[0])} status {rng.choice(old.VALUES[1])} count {rng.choice(old.VALUES[2])}';records=prefix.removeprefix('<bos> records : ').split(' ; ');records.insert(rng.randrange(3),extra)
  for i,r in enumerate(records):
   words=r.split();pairs=[words[j:j+2] for j in (1,3,5)];rng.shuffle(pairs);records[i]=' '.join([words[0]]+[w for pair in pairs for w in pair])
  out.append(('<bos> records : '+' ; '.join(records)+' ; question : '+question,a,f,v))
 return out
def evaluate(path):
 m=load(path);report={}
 for name,rows in [('heldout60',old.TEST),('shifted120',challenge())]:
  results=[]
  for p,a,f,v in rows:
   t=time.perf_counter_ns();got=generate(m,p);results.append({'prompt':p,'expected':a,'actual':got,'exact':got==a,'value_present':v in got.split(),'ms':(time.perf_counter_ns()-t)/1e6})
  report[name]={'exact':sum(r['exact'] for r in results),'value_present':sum(r['value_present'] for r in results),'total':len(rows),'median_ms':float(np.median([r['ms'] for r in results])),'p95_ms':float(np.percentile([r['ms'] for r in results],95)),'results':results}
 return {'parameters':sum(p.numel() for p in m.parameters()),'bytes':path.stat().st_size,**report}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--steps',type=int,default=300);p.add_argument('--resume',action='store_true');p.add_argument('--benchmark',action='store_true');a=p.parse_args()
 if a.train:train(ROOT,a.steps,a.resume)
 if a.benchmark:(ROOT/'copy-benchmark.json').write_text(json.dumps({f:evaluate(ROOT/f'copy-{f}.safetensors') for f in ('fp32','int8')},indent=2)+'\n')
