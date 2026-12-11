"""Matched autoregressive generator experiment: learned source-only pointer mixture."""
import argparse,collections,hashlib,json,random,time
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
import train31 as b
import train32 as t
ROOT=t.ROOT
PARENT='b8741c8b6e4cc6d66d023a32e27a797ae3e10f9f4c7348e09591cc3253b72e47'
UNKNOWN='Unknown.'
def build():
    rng=random.Random(32202);train=[];test=[];used=set()
    train_names='crate lantern instrument parcel bottle motor folder vessel ticket sample bench cabinet'.split();test_names='telescope valve harp spool saddle badge tripod kettle easel anchor compass basket'.split()
    def code():
        while True:
            v=''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(2))+str(rng.randrange(10,100))
            if v not in used:used.add(v);return v
    def rows(i,names,novel=False):
        x,y=rng.sample(names,2);v,w=code(),code();f=rng.choice(['code','label','reference']);q=f'What is the {f} of the {x}?';n=f'What is the price of the {x}?';m=f'User: My {x} has {f} {v}. Assistant: Noted. User: What is its {f}?'
        if i%2:fact=f'Record: The {x} has {f} {v}. The {y} has {f} {w}.'
        else:fact=f'Record: The {y} has {f} {w}. The {x} has {f} {v}.'
        if novel:
            fact=f'Inventory excerpt: {y}, {f} {w}; {x}, {f} {v}.';q=f'Which {f} appears next to {x}?';n=f'Who manufactured {x}?';m=f'User: Remember {v} for the {x}. Assistant: I have noted it. User: Give me the saved {f}.'
        return [(fact+' Question: '+q,v+'.','copy'),(fact+' Question: '+n,UNKNOWN,'missing'),(m,v+'.','memory')]
    # Use disjoint generated values, names and half of the test in a novel wording family.
    for i in range(960):train.extend(rows(i,train_names))
    for i in range(24):test.extend(rows(i,test_names,i>=12))
    assert not {x[0] for x in train}&{x[0] for x in test};(ROOT/'copy-data.json').write_text(json.dumps({'train':train,'heldout':test},indent=2));print('copy curriculum',len(train),len(test),b.sha(ROOT/'copy-data.json'))
class PointerLM(b.LM):
    def __init__(self,v):
        super().__init__('large',v);self.query=nn.Linear(192,64,bias=False);self.key=nn.Linear(192,64,bias=False);self.gate=nn.Linear(192,1);nn.init.constant_(self.gate.bias,-2.)
    def forward(self,x):
        h=self.norm(self.blocks(self.emb(x)+self.pos(torch.arange(x.shape[1]))));base=self.head(h).softmax(-1);n=x.shape[1];idx=torch.arange(n);after=(x==b.SEP).cumsum(-1)>0
        # Only prompt tokens may be copied; answer tokens never enter the source distribution.
        source=(~after)&(x!=b.PAD)&(x!=b.BOS)&(x!=b.EOS);mask=source[:,None,:]&(idx[None,:,None]>=idx[None,None,:]);logit=self.query(h)@self.key(h).transpose(1,2)/8;attn=logit.masked_fill(~mask,-1e9).softmax(-1)*mask;attn=attn/attn.sum(-1,keepdim=True).clamp_min(1e-12)
        copy=torch.zeros_like(base).scatter_add(-1,x[:,None,:].expand(-1,n,-1),attn);g=self.gate(h).sigmoid()*after.unsqueeze(-1)*mask.any(-1,keepdim=True)
        return ((1-g)*base+g*copy).clamp_min(1e-12).log()
def setup(arch,v):
    torch.manual_seed(32203);m=PointerLM(v) if arch=='pointer' else b.LM('large',v);return m,torch.optim.AdamW(m.parameters(),lr=.0005)
def restore(arch,v,path,finger):
    m,o=setup(arch,v);z=load_file(str(path));assert bytes(z['fingerprint'].tolist()).decode()==finger
    for n,p in m.named_parameters():p.data.copy_(z['m.'+n]);o.state[p]={k:z['o.'+n+'.'+k] for k in ('step','exp_avg','exp_avg_sq')}
    return m,o,int(z['step'][0])
def load(arch,v,path):
    m,_=setup(arch,v);z=load_file(str(path));d={k:(a.float()*z[k+'.scale'] if k+'.scale' in z else a) for k,a in z.items() if not k.endswith('.scale')};d['head.weight']=d['emb.weight'];m.load_state_dict(d);return m.eval()
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','control','pointer','evaluate']);p.add_argument('--steps',type=int,default=320);a=p.parse_args();torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    if a.phase=='build':build();return
    tok,seq,hold,_,_,_,_,_=t.data();source=ROOT/'replay/state.safetensors';assert b.sha(source)==PARENT;d=t.read(ROOT/'copy-data.json');rows=collections.defaultdict(list)
    for q,y,task in d['train']:
        x,z=tok.encode(q),tok.encode(y);assert len(x)+len(z)+3<=b.CONTEXT+1;rows[task].append((x,z))
    if a.phase=='evaluate':
        report={}
        for arch,folder in [('parent',ROOT/'replay'),('control',ROOT/'copy-control'),('pointer',ROOT/'copy-pointer')]:
            out={}
            for fmt in ('fp32','int8'):
                m=load(arch,tok.size,folder/f'{fmt}.safetensors');assert all(torch.isfinite(p).all() for p in m.parameters());x=torch.tensor([[b.BOS,12,34,b.SEP,56,78]]);y=torch.tensor([[b.BOS,12,34,b.SEP,56,90]])
                with torch.inference_mode():torch.testing.assert_close(m(x)[:,:5],m(y)[:,:5],atol=2e-5,rtol=2e-5)
                r=b.evaluate(m,tok,d['heldout']);out[fmt]={'fresh':r,'prose':b.perplexity(m,hold,160),'params':sum(p.numel() for p in m.parameters()),'causal_prefix':True,'bytes':(folder/f'{fmt}.safetensors').stat().st_size};print(arch,fmt,r['by_task'],out[fmt]['prose']['perplexity'],flush=True)
            report[arch]=out;(ROOT/'copy-benchmark.json').write_text(json.dumps(report,indent=2))
        return
    arch=a.phase;dest=ROOT/('copy-'+arch);dest.mkdir(exist_ok=True);m,o=setup(arch,tok.size);z=load_file(str(source));finger=t.fingerprint([PARENT,b.sha(ROOT/'copy-data.json'),arch,a.steps,'pointer-v1']);trace=[];begin=time.monotonic()
    for n,p in m.named_parameters():
        if 'm.'+n in z:p.data.copy_(z['m.'+n]);o.state[p]={k:z['o.'+n+'.'+k] for k in ('step','exp_avg','exp_avg_sq')}
    def run(first,last):
        m.train()
        for g in o.param_groups:g['lr']=.0005
        for i in range(first,last):
            x,y=b.pre_batch(seq,322000+i) if i%5==0 else b.sft_batch(rows,322000+i);loss=b.step_train(m,o,x,y)
            if (i+1)%80==0:trace.append([i+1,loss]);print(arch,i+1,loss,flush=True)
            if i+1==a.steps-10:b.save(m,o,i+1,5,finger,dest/'interrupted.safetensors')
    run(0,a.steps);b.save(m,o,a.steps,5,finger,dest/'state.safetensors');b.export(m,dest);sec=time.monotonic()-begin;orig=b.sha(dest/'state.safetensors');m,o,start=restore(arch,tok.size,dest/'interrupted.safetensors',finger);run(start,a.steps);b.save(m,o,a.steps,5,finger,dest/'recovered.safetensors');assert b.sha(dest/'recovered.safetensors')==orig;(dest/'recovered.safetensors').unlink();assert b.sha(source)==PARENT
    (dest/'training.json').write_text(json.dumps({'parent':PARENT,'state':orig,'steps':a.steps,'seconds':sec,'recovery_exact':True,'loss':trace},indent=2))
if __name__=='__main__':main()
