"""Experimental autoregressive GRU. Synthetic grounding benchmark; not a general LLM."""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file,load_file
ROOT=Path(__file__).resolve().parent
NAMES='amber birch cedar delta elm flint grove hazel iris jade kelp linen maple nova olive pine quartz reed slate tulip umber violet willow zinc'.split()
VALUES=[ 'attic cellar depot garage harbor kitchen library office porch shed studio vault'.split(), 'ready pending delayed closed'.split(), 'one two three four five six seven eight nine ten eleven twelve'.split() ]
FIELDS=['location','status','count']
QUESTIONS=['where is {name}','what is the status of {name}','how many units of {name}']
ANSWERS=['{name} is at the {value} .','the status of {name} is {value} .','the record lists {value} units of {name} .']
def cases(test,n,seed):
    rng=random.Random(seed);out=[];seen=set()
    while len(out)<n:
        names=rng.sample(NAMES,2);target=rng.randrange(2);field=rng.randrange(3);values=[[rng.choice(v) for v in VALUES] for _ in names];value=values[target][field];held=(NAMES.index(names[target])+VALUES[field].index(value))%5==0
        if held!=test:continue
        context=' ; '.join(f'{name} location {row[0]} status {row[1]} count {row[2]}' for name,row in zip(names,values));prompt=f'<bos> records : {context} ; question : '+QUESTIONS[field].format(name=names[target])+' ? answer :';answer=ANSWERS[field].format(name=names[target],value=value)+' <eos>'
        if (prompt,answer) in seen:continue
        seen.add((prompt,answer));out.append((prompt,answer,FIELDS[field],value))
    return out
TRAIN=cases(False,1800,1801);TEST=cases(True,60,1802)
VOCAB=['<pad>']+sorted(set(' '.join(p+' '+a for p,a,_,_ in TRAIN).split()));stoi={s:i for i,s in enumerate(VOCAB)}
assert set(' '.join(p+' '+a for p,a,_,_ in TEST).split())<=set(VOCAB)
FINGER=hashlib.sha256(json.dumps([TRAIN,VOCAB,'gru448-v1']).encode()).hexdigest()
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(len(VOCAB),128);self.rnn=nn.GRU(128,448,num_layers=2,batch_first=True);self.head=nn.Linear(448,len(VOCAB))
    def forward(self,x,state=None):
        z,state=self.rnn(self.embedding(x),state);return self.head(z),state
def setup():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(1803);m=Model();return m,torch.optim.AdamW(m.parameters(),lr=.002)
def batch(step,size=16):
    rng=random.Random(1804+step);seq=[];labels=[]
    for _ in range(size):
        p,a,_,_=TRAIN[rng.randrange(len(TRAIN))];q=[stoi[t] for t in p.split()];y=[stoi[t] for t in a.split()];seq.append(q+y);labels.append([-100]*(len(q)-1)+y)
    width=max(len(s)-1 for s in seq);return torch.tensor([s[:-1]+[0]*(width-len(s)+1) for s in seq]),torch.tensor([s+[-100]*(width-len(s)) for s in labels])
def atomic(path,data):
    tmp=path.with_suffix('.tmp');save_file({k:v.detach().cpu().contiguous() for k,v in data.items()},str(tmp));tmp.replace(path)
def save_state(path,m,opt,step):
    d={f'model.{k}':v for k,v in m.state_dict().items()};d['step']=torch.tensor([step]);d['fingerprint']=torch.tensor(list(FINGER.encode()),dtype=torch.uint8)
    for name,p in m.named_parameters():
        for k,v in opt.state[p].items():d[f'optim.{name}.{k}']=v
    atomic(path,d)
def restore(path,m,opt):
    d=load_file(str(path));assert bytes(d['fingerprint'].tolist()).decode()==FINGER;m.load_state_dict({k[6:]:v for k,v in d.items() if k.startswith('model.')})
    for name,p in m.named_parameters():opt.state[p]={k:d[f'optim.{name}.{k}'] for k in ('step','exp_avg','exp_avg_sq')}
    return int(d['step'][0])
def train(out,steps,resume=False):
    m,opt=setup();start=restore(out/'generator-state.safetensors',m,opt) if resume else 0
    if not 0<=start<=steps<=2000:raise ValueError('invalid steps')
    m.train();losses=[]
    for step in range(start,steps):
        x,y=batch(step);opt.zero_grad(set_to_none=True);logits,_=m(x);loss=nn.functional.cross_entropy(logits.reshape(-1,len(VOCAB)),y.reshape(-1),ignore_index=-100);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();losses.append(float(loss.detach()))
        if (step+1)%20==0:print('step',step+1,'loss',round(sum(losses[-20:])/len(losses[-20:]),4),flush=True)
    save_state(out/'generator-state.safetensors',m,opt,steps);d=m.state_dict();atomic(out/'generator-fp32.safetensors',d);q={}
    for k,v in d.items():
        if v.ndim>1:
            scale=v.abs().amax().clamp_min(1e-8)/127;q[k]=torch.round(v/scale).clamp(-127,127).to(torch.int8);q[k+'.scale']=scale.reshape(1)
        else:q[k]=v
    atomic(out/'generator-int8.safetensors',q)
def load(path):
    m,_=setup();d=load_file(str(path));m.load_state_dict({k:v.float()*d[k+'.scale'] if k+'.scale' in d else v for k,v in d.items() if not k.endswith('.scale')});return m.eval()
@torch.inference_mode()
def generate(m,prompt):
    x=torch.tensor([[stoi[s] for s in prompt.split()]]);logits,state=m(x);out=[]
    for _ in range(20):
        token=int(logits[0,-1].argmax());word=VOCAB[token];out.append(word)
        if word=='<eos>':break
        logits,state=m(torch.tensor([[token]]),state)
    return ' '.join(out)
def evaluate(path):
    m=load(path);results=[]
    for p,a,f,value in TEST:
        t=time.perf_counter_ns();got=generate(m,p);ms=(time.perf_counter_ns()-t)/1e6;results.append({'prompt':p,'expected':a,'actual':got,'field':f,'exact':got==a,'value_present':value in got.split(),'ms':ms})
    return {'parameters':sum(p.numel() for p in m.parameters()),'train_cases':len(TRAIN),'heldout_cases':len(TEST),'exact':sum(x['exact'] for x in results),'value_present':sum(x['value_present'] for x in results),'median_ms':float(np.median([x['ms'] for x in results])),'p95_ms':float(np.percentile([x['ms'] for x in results],95)),'weight_bytes':path.stat().st_size,'results':results}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=100);p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    if a.train:train(ROOT,a.steps,a.resume)
    if a.benchmark:(ROOT/'generator-benchmark.json').write_text(json.dumps({f:evaluate(ROOT/f'generator-{f}.safetensors') for f in ('fp32','int8')},indent=2)+'\n')
