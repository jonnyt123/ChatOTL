"""CPU language generation experiment, independent of production."""
import argparse,hashlib,json,random,re,time
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file,load_file
ROOT=Path(__file__).resolve().parent
TASKS=['addition','comparison','memory','evidence','planning','format']
def corpus():
    colors='blue green red silver white black gold purple'.split();objects='notebook jacket bicycle lamp guitar desk backpack camera'.split()
    plans={'study':'review the notes then practice a question .','travel':'check the route then pack your bag .','writing':'outline the idea then write a draft .','repair':'inspect the device then test the fix .','exercise':'warm up then practice slowly .','cooking':'prepare the ingredients then follow the recipe .'}
    tr=[];te=[];nov=[]
    for a in range(8):
        for b in range(8):
            x,y=a+1,b+1;c,d=colors[a],colors[b];obj=objects[b];topic=list(plans)[a%6]
            rows=[('addition',[f'add {x} and {y}',f'what is {x} plus {y}',f'give the sum of {x} and {y}'],f'the sum is {x+y} .'),('comparison',[f'compare {x} and {y} which is larger',f'which number is larger {x} or {y}',f'of {x} and {y} give the larger number'],'both numbers are equal .' if x==y else f'{max(x,y)} is larger .'),('memory',[f'user : my {obj} is {c} . assistant : noted . user : what color is my {obj}',f'user : i prefer {c} for my {obj} . assistant : noted . user : remind me of my color',f'user : my {obj} is {c} . assistant : noted . user : remind me what color i prefer'],f'your {obj} is {c} .'),('planning',[f'give a short plan for {topic}',f'help me plan {topic} in two steps',f'for {topic} give me a two step plan'],plans[topic]),('format',[f'list {c} then {d}',f'write {c} followed by {d}',f'give {c} and {d} in that order'],f'{c} , {d} .')]
            for attr in ['price','color']:
                rows.append(('evidence',[f'record : the {obj} is {c} . question : what is the {attr}',f'given : {obj} color {c} . question : report the {attr}',f'question : give the {attr} . record : {obj} is {c}'],'the record does not give that information .' if attr=='price' else f'the record says {c} .'))
            for task,p,ans in rows:
                (te if (a*3+b)%5==0 else tr).extend((z,ans,task) for z in p[:2]);nov.append((p[2],ans,task))
    return sorted(set(tr)),sorted(set(te)-set(tr)),sorted(set(nov)-set(tr)-set(te))
TRAIN,TEST,NOVEL=corpus()
def tok(s):return re.findall(r'\w+|[^\w\s]',s.lower())
VOCAB=['<pad>','<bos>','<sep>','<eos>','<unk>']+sorted({w for p,y,_ in TRAIN for w in tok(p+' '+y)})
ID={w:i for i,w in enumerate(VOCAB)};V=len(VOCAB)
FINGER=hashlib.sha256(json.dumps([TRAIN,VOCAB,'batch30-v1']).encode()).hexdigest()
def encode(s):return [ID.get(w,4) for w in tok(s)]
def batch(rows):
    pairs=[]
    for p,y,_ in rows:
        pre=[1]+encode(p)+[2];ans=encode(y)+[3];pairs.append((pre+ans[:-1],[-100]*(len(pre)-1)+ans))
    n=max(len(x) for x,y in pairs);return torch.tensor([x+[0]*(n-len(x)) for x,y in pairs]),torch.tensor([y+[-100]*(n-len(y)) for x,y in pairs])
class LM(nn.Module):
    def __init__(self,arch):
        super().__init__();self.arch=arch;self.emb=nn.Embedding(V,96)
        if arch=='gru':self.core=nn.GRU(96,160,2,batch_first=True);self.head=nn.Linear(160,V)
        else:self.pos=nn.Embedding(64,96);self.core=nn.TransformerEncoder(nn.TransformerEncoderLayer(96,4,192,dropout=0,batch_first=True,norm_first=True),2,enable_nested_tensor=False);self.head=nn.Linear(96,V)
    def forward(self,x):
        h=self.emb(x)
        if self.arch=='gru':h=self.core(h)[0]
        else:h=self.core(h+self.pos(torch.arange(x.size(1))),mask=torch.ones(x.size(1),x.size(1),dtype=torch.bool).triu(1),is_causal=True)
        return self.head(h)
def init(arch):
    torch.manual_seed(3004);m=LM(arch);return m,torch.optim.AdamW(m.parameters(),lr=.002)
def checkpoint(m,o,step,path):
    s={'step':torch.tensor([step]),'fingerprint':torch.tensor(list(FINGER.encode()),dtype=torch.uint8)}
    for n,p in m.named_parameters():
        s['m.'+n]=p.detach().contiguous()
        for k,v in o.state[p].items():s['o.'+n+'.'+k]=v.contiguous()
    tmp=path.with_suffix('.tmp');save_file(s,str(tmp));tmp.replace(path)
def restore(arch,path):
    m,o=init(arch);s=load_file(str(path));assert bytes(s['fingerprint'].tolist()).decode()==FINGER
    for n,p in m.named_parameters():p.data.copy_(s['m.'+n]);o.state[p]={k:s['o.'+n+'.'+k] for k in ('step','exp_avg','exp_avg_sq')}
    return m,o,int(s['step'][0])
def train(arch,steps,resume=None,save_at=None):
    m,o,start=(*init(arch),0) if resume is None else restore(arch,resume);m.train();begin=time.monotonic()
    for i in range(start,steps):
        r=random.Random(4000+i);x,y=batch([TRAIN[r.randrange(len(TRAIN))] for _ in range(32)]);o.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(m(x).reshape(-1,V),y.flatten(),ignore_index=-100);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if save_at==i+1:checkpoint(m,o,i+1,ROOT/f'{arch}-interrupted.safetensors')
        if (i+1)%100==0:print(arch,i+1,float(loss.detach()),round(time.monotonic()-begin,2),flush=True)
    checkpoint(m,o,steps,ROOT/f'{arch}-state.safetensors');return m,float(loss.detach()),time.monotonic()-begin

def export(m,arch):
    d={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(d,str(ROOT/f'{arch}-fp32.safetensors'));q={}
    for k,v in d.items():
        if v.ndim>=2:
            scale=v.abs().amax(dim=tuple(range(1,v.ndim)),keepdim=True).clamp_min(1e-8)/127;q[k]=torch.round(v/scale).clamp(-127,127).to(torch.int8);q[k+'.scale']=scale
        else:q[k]=v
    save_file(q,str(ROOT/f'{arch}-int8.safetensors'))
def load(arch,path):
    d=load_file(str(path));m=LM(arch);m.load_state_dict({k:(v.float()*d[k+'.scale'] if k+'.scale' in d else v) for k,v in d.items() if not k.endswith('.scale')});return m.eval()
@torch.inference_mode()
def evaluate(m,rows):
    result=[];begin=time.monotonic()
    for start in range(0,len(rows),24):
        rr=rows[start:start+24];seqs=[[1]+encode(p)+[2] for p,_,_ in rr];out=[[] for _ in rr];done=[False]*len(rr)
        for _ in range(22):
            lens=[len(s) for s in seqs];x=torch.tensor([s+[0]*(max(lens)-len(s)) for s in seqs]);pred=m(x)[torch.arange(len(rr)),torch.tensor(lens)-1].argmax(-1).tolist()
            for j,t in enumerate(pred):
                if not done[j]:
                    if t==3:done[j]=True
                    else:out[j].append(VOCAB[t]);seqs[j].append(t)
            if all(done):break
        for (p,y,t),a,e in zip(rr,out,done):result.append(dict(prompt=p,expected=y,generated=' '.join(a),eos=e,task=t,correct=e and ' '.join(a)==y))
    return dict(correct=sum(r['correct'] for r in result),total=len(result),by_task={t:[sum(r['correct'] for r in result if r['task']==t),sum(r['task']==t for r in result)] for t in TASKS},seconds=time.monotonic()-begin,results=result)
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=400);a=p.parse_args();assert a.steps>20;torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    (ROOT/'vocab.json').write_text(json.dumps(VOCAB));report={'data':dict(train=len(TRAIN),heldout=len(TEST),novel=len(NOVEL),overlap=len(set(TRAIN)&(set(TEST)|set(NOVEL))),vocab=V,fingerprint=FINGER)}
    for arch in ('gru','transformer'):
        m,loss,elapsed=train(arch,a.steps,save_at=a.steps-20);export(m,arch);orig=(ROOT/f'{arch}-state.safetensors').read_bytes();train(arch,a.steps,resume=ROOT/f'{arch}-interrupted.safetensors');recovery=orig==(ROOT/f'{arch}-state.safetensors').read_bytes();assert recovery
        report[arch]=dict(params=sum(p.numel() for p in m.parameters()),steps=a.steps,loss=loss,seconds=elapsed,recovery_exact=recovery,formats={})
        for fmt in ('fp32','int8'):
            m=load(arch,ROOT/f'{arch}-{fmt}.safetensors');report[arch]['formats'][fmt]=dict(heldout=evaluate(m,TEST),novel=evaluate(m,NOVEL))
        (ROOT/'benchmark.json').write_text(json.dumps(report,indent=2));print(arch,{f:{s:r['correct'] for s,r in v.items()} for f,v in report[arch]['formats'].items()},flush=True)
if __name__=='__main__':main()
