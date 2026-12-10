"""Matched evidence contrasts and a nonlinear independently calibrated gate."""
import hashlib,json,random,tempfile
from pathlib import Path
import numpy as np,torch
from torch import nn
from safetensors.torch import load_file
import gate25 as prior
base=prior.base; ROOT=prior.ROOT; F=prior.FIELDS
FILES=['paired-fp32.safetensors','paired-int8.safetensors','paired-state.safetensors']
FINGER=hashlib.sha256((prior.FINGER+'paired25-v1').encode()).hexdigest()
def matched(seed,count):
 rng=random.Random(seed);rows=[]
 for i in range(count):
  original=base.old.TRAIN[rng.randrange(len(base.old.TRAIN))];p,a=base.augment(original,rng);facts,q=base.parse(p);name=next(n for n,k,v in facts if n in q);field=original[2];label=F.index(field)
  if rng.random()<.65:
   cue=rng.choice(base.CUES[label]);q=(rng.choice(base.PREFIX)+' '+cue+' '+rng.choice(base.SUFFIX).format(name=name)).split()
  def render(ff,qq):
   records={}
   for n,k,v in ff:records.setdefault(n,[]).append((k,v))
   if name not in records:records[name]=[(F[(label+1)%3],'unlisted')]
   return '<bos> records : '+' ; '.join(' '.join([n]+[w for pair in pairs for w in pair]) for n,pairs in records.items())+' ; question : '+' '.join(qq)+' ? answer :'
  p=render(facts,q);rows.append((p,a,label,'positive'));rows.append((render([(n,k,v) for n,k,v in facts if (n,k)!=(name,field)],q),'<eos>',label,'missing'));rows.append((p.split(' ; question : ')[0]+' ; '+name+' '+field+' conflicting_value ; question : '+' '.join(q)+' ? answer :','<eos>',label,'conflict'))
 return rows
class Head(nn.Module):
 def __init__(self):super().__init__();self.field=nn.Linear(512,4);self.gate=nn.Sequential(nn.Linear(23,32),nn.Tanh(),nn.Linear(32,1))
 def forward(self,x,e):
  logits=self.field(x);pr=logits.softmax(-1);return logits,self.gate(torch.cat([pr,e,(pr.unsqueeze(-1)*e[:,:8].reshape(-1,4,2)).flatten(1)],1)).squeeze(1)
def setup():torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(2551);m=Head();return m,torch.optim.AdamW(m.parameters(),lr=.012)
def save(out,m,opt,step):
 d=m.state_dict();state={'model.'+k:v for k,v in d.items()};state.update(step=torch.tensor([step]),fingerprint=torch.tensor(list(FINGER.encode()),dtype=torch.uint8))
 for n,p in m.named_parameters():
  for k,v in opt.state[p].items():state[f'optim.{n}.{k}']=v
 base.old.atomic(out/FILES[2],state);base.old.atomic(out/FILES[0],d);quant={}
 for k,v in d.items():
  if v.ndim>1:
   scale=v.abs().amax().clamp_min(1e-8)/127;quant[k]=torch.round(v/scale).clamp(-127,127).to(torch.int8);quant[k+'.scale']=scale.reshape(1)
  else:quant[k]=v
 base.old.atomic(out/FILES[1],quant)
def train(out=ROOT,steps=500,resume=False):
 m,o=setup();start=0
 if resume:
  d=load_file(str(out/FILES[2]));assert bytes(d['fingerprint'].tolist()).decode()==FINGER;start=int(d['step'][0]);m.load_state_dict({k[6:]:v for k,v in d.items() if k.startswith('model.')})
  for n,p in m.named_parameters():o.state[p]={k:d[f'optim.{n}.{k}'] for k in ('step','exp_avg','exp_avg_sq')}
 rows=prior.make(2502,0,3000)+matched(2552,1000);x,e=map(torch.tensor,prior.data(rows));y=torch.tensor([k for p,a,k,t in rows]);z=torch.tensor([float(a=='<eos>') for p,a,k,t in rows]);sw=torch.where(z>0,.5/z.mean(),.5/(1-z.mean()))
 for i in range(start,steps):
  ix=torch.tensor(random.Random(2553+i).sample(range(len(y)),128));o.zero_grad();logits,p=m(x[ix],e[ix]);loss=nn.functional.cross_entropy(logits,y[ix])+nn.functional.binary_cross_entropy_with_logits(p,z[ix],weight=sw[ix]);loss.backward();o.step()
 save(out,m,o,steps)
def load(fmt):
 m,_=setup();d=load_file(str(ROOT/f'paired-{fmt}.safetensors'));m.load_state_dict({k:v.float()*d[k+'.scale'] if k+'.scale' in d else v for k,v in d.items() if not k.endswith('.scale')});return m.eval()
@torch.inference_mode()
def probs(m,rows):
 x,e=map(torch.tensor,prior.data(rows));return m(x,e)[1].sigmoid().numpy()
def benchmark():
 report={};old=json.loads((ROOT/'gate-benchmark.json').read_text());cal=prior.make(2504,1,600)
 for fmt in ('fp32','int8'):
  m=load(fmt);p=probs(m,cal);threshold=float(np.nextafter(np.max(p[[a!='<eos>' for _,a,_,_ in cal]]),np.float32(np.inf)));out={'threshold':threshold,'calibration_negatives_rejected':sum(int(v>=threshold and a=='<eos>') for v,(_,a,_,_) in zip(p,cal)),'suites':{}}
  for name,suite in old[fmt]['suites'].items():
   rows=suite['results'];pp=probs(m,[(r['prompt'],r['expected'],0,'') for r in rows]);rr=[{**r,'answer':'<eos>' if v>=threshold else r['raw'],'p_abstain':float(v)} for r,v in zip(rows,pp)];out['suites'][name]=dict(total=len(rr),raw_correct=suite['raw_correct'],correct=sum(r['answer']==r['expected'] for r in rr),false_abstain=sum(r['expected']!='<eos>' and r['answer']=='<eos>' for r in rr),results=rr)
  report[fmt]=out
 (ROOT/'paired-benchmark.json').write_text(json.dumps(report,indent=2)+'\n');print({f:{k:(v['raw_correct'],v['correct'],v['total'],v['false_abstain']) for k,v in a['suites'].items()} for f,a in report.items()},flush=True)
if __name__=='__main__':
 train();benchmark()
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);train(d,173);train(d,500,True)
  for f in FILES:assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('Recovery exact',flush=True)
