"""Question-only learned vocabulary extension from exact Batch 20 optimizer state."""
import argparse, hashlib, json, random, time, tempfile, shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
import generator18 as old, copy19 as prior
ROOT=Path(__file__).resolve().parent
VOCAB=old.VOCAB+['<unk>']; ID={w:i for i,w in enumerate(VOCAB)}; V=len(VOCAB); UNK=ID['<unk>']
FILES=['fact21-fp32.safetensors','fact21-int8.safetensors','fact21-state.safetensors']
TRAIN_FORMS=[['where can {name} be found','locate {name}','give the position of {name}','what location is listed for {name}','in what place is {name}','provide the address of {name}','which site has {name}'],['report the condition of {name}','what state is listed for {name}','give the status recorded for {name}','provide the current status of {name}','tell me the condition for {name}','what stage is {name} in'],['report the number of units for {name}','what count is listed for {name}','give the quantity of {name}','how many are recorded for {name}','what amount is listed for {name}','number of items belonging to {name}','provide the unit count of {name}']]
FRESH_FORMS=[['which site is listed as the location of {name}','the record places {name} at which address','can you report where {name} is found'],['which condition is recorded as the current state of {name}','can you provide the stage listed for {name}','the record reports what status for {name}'],['which quantity does the record list for {name}','the recorded number of items for {name} is what','can you report the amount of units belonging to {name}']]
EXTRA=sorted({w for forms in TRAIN_FORMS for s in forms for w in s.split() if w not in ID and w!='{name}'})
QID={**ID,**{w:V+i for i,w in enumerate(EXTRA)}}
BASE_FINGER=hashlib.sha256(json.dumps([old.TRAIN,VOCAB,'factcopy20-v1']).encode()).hexdigest()
BASE_HASH=hashlib.sha256((ROOT/'base-state.safetensors').read_bytes()).hexdigest()
FINGER=hashlib.sha256(json.dumps([BASE_HASH,TRAIN_FORMS,EXTRA,'factcopy21']).encode()).hexdigest()
def parse(p):
    prefix,q=p.split(' ; question : '); facts=[]
    for rec in prefix.removeprefix('<bos> records : ').split(' ; '):
        w=rec.split()
        if len(w)<3 or len(w)%2==0 or len(set(w[1::2]))!=len(w[1::2]) or not set(w[1::2])<=set(old.FIELDS): raise ValueError('invalid record')
        facts.extend((w[0],w[i],w[i+1]) for i in range(1,len(w),2))
    return facts,q.split(' ? answer :')[0].split()
def encode(p,a=''):
    facts,q=parse(p); vocab=list(VOCAB); local=dict(ID)
    for w in [w for f in facts for w in f]+q:
        if w not in local: local[w]=len(vocab);vocab.append(w)
    # Entity equality is a feature, not an answer selector; all facts compete.
    return [[local[n],ID[k],local[v],int(n in q)] for n,k,v in facts],[QID.get(w,UNK) for w in q],[local.get(w,UNK) for w in a.split()],vocab
def augment(row,rng):
    p,a,_,_=row;facts,q=parse(p);records={}
    for n,k,v in facts:records.setdefault(n,[]).append([k,v])
    for _ in range(rng.randrange(3)):
        n=rng.choice([n for n in old.NAMES if n not in records]);records[n]=[[k,rng.choice(v)] for k,v in zip(old.FIELDS,old.VALUES)]
    items=list(records.items());rng.shuffle(items)
    for _,pairs in items:rng.shuffle(pairs)
    name=next(n for n in records if n in q);field=old.FIELDS.index(row[2]);items=[(n,[pair for pair in pairs if (n==name and pair[0]==row[2]) or rng.random()>.18]) for n,pairs in items];items=[(n,pairs) for n,pairs in items if pairs]
    if rng.random()<.70:q=rng.choice(TRAIN_FORMS[field]).format(name=name).split()
    return '<bos> records : '+' ; '.join(' '.join([n]+[w for pair in pairs for w in pair]) for n,pairs in items)+' ; question : '+' '.join(q)+' ? answer :',a
def batch(rows):
    z=[encode(p,a) for p,a in rows];nf=max(len(f) for f,q,y,v in z);nq=max(len(q) for f,q,y,v in z);ny=max(len(y) for f,q,y,v in z)
    x=torch.tensor([f+[[0]*4]*(nf-len(f)) for f,q,y,v in z]);q=torch.tensor([q+[0]*(nq-len(q)) for f,q,y,v in z]);y=torch.tensor([y+[0]*(ny-len(y)) for f,q,y,v in z]);d=torch.cat([torch.full((len(z),1),ID['<bos>']),y[:,:-1]],1);return x,q,d,y,max(len(v) for f,q,y,v in z)
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(V,48,padding_idx=0);self.question=nn.GRU(48,64,batch_first=True);self.key=nn.Sequential(nn.Linear(49,64),nn.Tanh());self.query=nn.Linear(64,64);self.dec=nn.GRU(112,96,batch_first=True);self.cross=nn.Linear(96,64);self.vocab=nn.Linear(160,V);self.gate=nn.Linear(160,3);self.qextra=nn.Embedding(len(EXTRA),48)
    def embed(self,x):return self.emb(torch.where(x<V,x,UNK))
    def forward(self,x,q,d,ext):
        qe=torch.where((q>=V).unsqueeze(-1),self.qextra((q-V).clamp(0,len(EXTRA)-1)),self.embed(q));qout,_=self.question(qe);qh=qout[torch.arange(q.shape[0]),(q!=0).sum(1)-1];keys=self.key(torch.cat([self.embed(x[:,:,1]),x[:,:,3:4].float()],-1));mask=x[:,:,1]==0
        h,_=self.dec(torch.cat([self.embed(d),qh[:,None,:].expand(-1,d.shape[1],-1)],-1));score=((self.cross(h)+self.query(qh)[:,None,:])@keys.transpose(1,2))/8
        att=score.masked_fill(mask[:,None,:],-1e9).softmax(-1);f=torch.cat([h,att@keys],-1);g=self.gate(f).softmax(-1);p=nn.functional.pad(self.vocab(f).softmax(-1),(0,ext-V))*g[:,:,:1]
        for col,gate in [(0,1),(2,2)]:p=p.scatter_add(2,x[:,:,col][:,None,:].expand(-1,d.shape[1],-1),att*g[:,:,gate:gate+1])
        return p.clamp_min(1e-9).log()
def setup():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(2020);m=Model();return m,torch.optim.AdamW(m.parameters(),lr=.0015)
def save(out,m,opt,step):
    d=m.state_dict();state={'model.'+k:v for k,v in d.items()};state.update(step=torch.tensor([step]),fingerprint=torch.tensor(list(FINGER.encode()),dtype=torch.uint8))
    for n,p in m.named_parameters():
        for k,v in opt.state[p].items():state[f'optim.{n}.{k}']=v
    old.atomic(out/FILES[2],state);old.atomic(out/FILES[0],d);quant={}
    for k,v in d.items():
        if v.ndim>1:
            scale=v.abs().amax().clamp_min(1e-8)/127;quant[k]=torch.round(v/scale).clamp(-127,127).to(torch.int8);quant[k+'.scale']=scale.reshape(1)
        else:quant[k]=v
    old.atomic(out/FILES[1],quant)
def train(out=ROOT,steps=600,resume=False):
    m,opt=setup();d=load_file(str(out/FILES[2] if resume else ROOT/'base-state.safetensors'))
    if bytes(d['fingerprint'].tolist()).decode()!=(FINGER if resume else BASE_FINGER):raise ValueError('wrong checkpoint')
    missing=m.load_state_dict({k[6:]:v for k,v in d.items() if k.startswith('model.')},strict=resume)
    if not resume:
        assert missing.missing_keys==['qextra.weight'] and not missing.unexpected_keys
        with torch.no_grad():m.qextra.weight.copy_(m.emb.weight[UNK].expand_as(m.qextra.weight))
    start=int(d['step'][0]);assert start>=300
    for n,p in m.named_parameters():
        if f'optim.{n}.step' in d:opt.state[p]={k:d[f'optim.{n}.{k}'] for k in ('step','exp_avg','exp_avg_sq')}
    if not 0<=start<=steps<=2000:raise ValueError('invalid steps')
    for step in range(start,steps):
        rng=random.Random(21000+step);x,q,d,y,ext=batch([augment(old.TRAIN[rng.randrange(len(old.TRAIN))],rng) for _ in range(32)]);opt.zero_grad(set_to_none=True);loss=nn.functional.nll_loss(m(x,q,d,ext).reshape(-1,ext),y.reshape(-1),ignore_index=0);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (step+1)%100==0:print(step+1,float(loss.detach()),flush=True)
    save(out,m,opt,steps)
def load(path):
    m,_=setup();d=load_file(str(path));m.load_state_dict({k:v.float()*d[k+'.scale'] if k+'.scale' in d else v for k,v in d.items() if not k.endswith('.scale')});return m.eval()
@torch.inference_mode()
def generate(m,p):
    x,q,_,v=encode(p);x=torch.tensor([x]);q=torch.tensor([q]);d=torch.tensor([[ID['<bos>']]]);out=[]
    for _ in range(20):
        t=int(m(x,q,d,len(v))[0,-1].argmax());out.append(v[t]);d=torch.cat([d,torch.tensor([[t]])],1)
        if v[t]=='<eos>':break
    return ' '.join(out)
def novel():
    rng=random.Random(2081);rows=[]
    for i in range(120):
        names=[f'entity{i}_{j}' for j in range(5+i%2)];target=rng.choice(names);field=i%3;records=[];value=None
        for n in names:
            vals=[f'place{i}_{rng.randrange(9)}',f'state{i}_{rng.randrange(9)}',f'amount{i}_{rng.randrange(9)}'];pairs=list(zip(old.FIELDS,vals));rng.shuffle(pairs);records.append(' '.join([n]+[w for pair in pairs for w in pair]))
            if n==target:value=vals[field]
        rng.shuffle(records);p='<bos> records : '+' ; '.join(records)+' ; question : '+old.QUESTIONS[field].format(name=target)+' ? answer :';a=old.ANSWERS[field].format(name=target,value=value)+' <eos>';rows.append((p,a,old.FIELDS[field],value))
    return rows
def fresh():
    rng=random.Random(21991);rows=[]
    for i in range(180):
        names=[f'novel_{i}_{j}' for j in range(4+i%4)];name=rng.choice(names);field=i%3;records=[];value=None
        for n in names:
            vals=[f'point_{i}_{rng.randrange(10)}',f'mode_{i}_{rng.randrange(10)}',f'qty_{i}_{rng.randrange(10)}'];pairs=[(k,v) for j,(k,v) in enumerate(zip(old.FIELDS,vals)) if (n==name and j==field) or rng.random()>.28];rng.shuffle(pairs)
            if pairs:records.append(' '.join([n]+[w for pair in pairs for w in pair]))
            if n==name:value=vals[field]
        rng.shuffle(records);q=FRESH_FORMS[field][(i//3)%3].format(name=name);p='<bos> records : '+' ; '.join(records)+' ; question : '+q+' ? answer :';a=old.ANSWERS[field].format(name=name,value=value)+' <eos>';rows.append((p,a,old.FIELDS[field],value))
    return rows
def prior_paraphrases():
    return [(r['prompt'],r['expected'],'unknown','') for r in json.loads((ROOT/'prior-paraphrases.json').read_text())['fp32']['results']]
def evaluate(path):
    m=load(path);out={}
    for name,rows in [('heldout60',old.TEST),('shifted120',prior.challenge()),('unseen120',novel()),('prior_paraphrase120',prior_paraphrases()),('fresh180',fresh())]:
        results=[]
        for p,a,f,v in rows:
            t=time.perf_counter_ns();got=generate(m,p);results.append({'prompt':p,'expected':a,'actual':got,'exact':got==a,'value_present':v in got.split(),'ms':(time.perf_counter_ns()-t)/1e6})
        out[name]={'exact':sum(r['exact'] for r in results),'value_present':sum(r['value_present'] for r in results),'total':len(rows),'median_ms':float(np.median([r['ms'] for r in results])),'p95_ms':float(np.percentile([r['ms'] for r in results],95)),'results':results}
    return {'parameters':sum(p.numel() for p in m.parameters()),'bytes':path.stat().st_size,**out}
def recovery():
    with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
        a,b=Path(a),Path(b)
        for p in (a,b):shutil.copy2(ROOT/FILES[2],p/FILES[2])
        step=int(load_file(str(ROOT/FILES[2]))['step'][0]);train(a,step+20,True);train(b,step+7,True);train(b,step+20,True)
        for f in FILES:assert (a/f).read_bytes()==(b/f).read_bytes(),f
    print('All three files match after interruption, including AdamW state.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--steps',type=int,default=600);p.add_argument('--resume',action='store_true');p.add_argument('--benchmark',action='store_true');p.add_argument('--recovery',action='store_true');a=p.parse_args()
    if a.train:train(ROOT,a.steps,a.resume)
    if a.benchmark:(ROOT/'benchmark.json').write_text(json.dumps({f:evaluate(ROOT/f'fact21-{f}.safetensors') for f in ('fp32','int8')},indent=2)+'\n')
    if a.recovery:recovery()
