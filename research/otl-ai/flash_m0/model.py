"""OTL Flash M0: independent CPU causal-model engineering only.
No external data/weights, no Nano imports, no production routing.
"""
import collections, hashlib, json, math, pathlib, random, unicodedata
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F
PAD,BOS,USER,ASSISTANT,EOS=range(5)
BYTE=5
MAX_SMOKE_STEPS=8
def require(condition,message):
    if not condition:raise ValueError(message)
def digest(x):return hashlib.sha256(x).hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())

class Tokenizer:
    """Reversible UTF-8 bytes, optionally with one deterministic pair-merge pass.
    Special IDs are structural only; user text cannot encode one.
    """
    def __init__(self,pairs=()):
        self.pairs=tuple(tuple(p) for p in pairs)
        require(len(self.pairs)<=256 and len(set(self.pairs))==len(self.pairs),'invalid pairs')
        require(all(len(p)==2 and all(type(x)==int and 0<=x<256 for x in p) for p in self.pairs),'invalid bytes')
        self.mapping={p:261+i for i,p in enumerate(self.pairs)}
        self.vocab=261+len(self.pairs)
    @classmethod
    def fit(cls,rows,limit=256):
        require(type(limit)==int and 0<=limit<=256,'merge budget')
        counts=collections.Counter()
        for r in rows:
            require(r['split']=='train','tokenizer may only fit training fixtures')
            for field in ('prompt','answer'):
                b=r[field].encode('utf-8');counts.update(zip(b,b[1:]))
        return cls([p for p,n in sorted(counts.items(),key=lambda x:(-x[1],x[0])) if n>=2][:limit])
    def encode(self,text):
        require(isinstance(text,str),'text expected')
        b=text.encode('utf-8');out=[];i=0
        while i<len(b):
            p=tuple(b[i:i+2])
            if p in self.mapping:out.append(self.mapping[p]);i+=2
            else:out.append(BYTE+b[i]);i+=1
        return out
    def decode(self,ids,errors='strict'):
        out=bytearray()
        for i in ids:
            require(type(i)==int and BYTE<=i<self.vocab,'special or invalid token in text')
            if i<261:out.append(i-BYTE)
            else:out.extend(self.pairs[i-261])
        return out.decode('utf-8',errors=errors)
    def manifest(self):return {'type':'flash-utf8-pair-v1','special_ids':{'pad':PAD,'bos':BOS,'user':USER,'assistant':ASSISTANT,'eos':EOS},'pairs':[list(p) for p in self.pairs],'vocab':self.vocab}
    @classmethod
    def restore(cls,m):
        t=cls(m['pairs']);require(t.manifest()==m,'tokenizer manifest mismatch');return t

@dataclass(frozen=True)
class Config:
    vocab:int
    width:int
    layers:int
    heads:int
    ff:int
    context:int=256
    def __post_init__(self):
        require(all(type(x)==int and x>0 for x in asdict(self).values()),'invalid dimensions')
        require(261<=self.vocab<=517 and self.width%self.heads==0 and self.context<=256,'invalid config')

class Block(nn.Module):
    def __init__(self,c):
        super().__init__();self.h=c.heads;self.d=c.width//c.heads
        self.n1=nn.LayerNorm(c.width);self.qkv=nn.Linear(c.width,3*c.width);self.proj=nn.Linear(c.width,c.width)
        self.n2=nn.LayerNorm(c.width);self.ff=nn.Sequential(nn.Linear(c.width,c.ff),nn.GELU(),nn.Linear(c.ff,c.width))
    def forward(self,x):
        b,t,w=x.shape
        q,k,v=self.qkv(self.n1(x)).view(b,t,3,self.h,self.d).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        x=x+self.proj(z.transpose(1,2).contiguous().view(b,t,w))
        return x+self.ff(self.n2(x))

class Flash(nn.Module):
    def __init__(self,c):
        super().__init__();self.config=c
        self.embed=nn.Embedding(c.vocab,c.width);self.pos=nn.Embedding(c.context,c.width)
        self.blocks=nn.ModuleList(Block(c) for _ in range(c.layers));self.norm=nn.LayerNorm(c.width)
        self.apply(self.init)
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,std=.02)
        if isinstance(m,nn.Linear) and m.bias is not None:nn.init.zeros_(m.bias)
    def forward(self,x):
        require(x.ndim==2 and 0<x.shape[1]<=self.config.context,'context overflow or empty')
        z=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        for b in self.blocks:z=b(z)
        return F.linear(self.norm(z),self.embed.weight)

def encode_example(row,tok,context):
    """Predict response bytes and exactly one EOS, not prompt or role tokens."""
    require(bool(row['prompt'].strip()) and bool(row['answer'].strip()),'empty text')
    prefix=[BOS,USER]+tok.encode(row['prompt'])+[ASSISTANT]
    answer=tok.encode(row['answer'])+[EOS]
    seq=prefix+answer
    require(len(seq)-1<=context,'example exceeds context; never silently truncate EOS')
    x=seq[:-1];y=seq[1:]
    labels=[-100]*(len(prefix)-1)+answer
    assert len(x)==len(y)==len(labels) and labels[-1]==EOS
    return x,labels
def collate(rows,tok,context):
    batch=[encode_example(r,tok,context) for r in rows];n=max(len(x) for x,y in batch)
    return (torch.tensor([x+[PAD]*(n-len(x)) for x,y in batch]),torch.tensor([y+[-100]*(n-len(y)) for x,y in batch]))
def objective(logits,y,eos_weight=4.):
    require(math.isfinite(eos_weight) and eos_weight>=1,'invalid EOS weight')
    mask=y.ne(-100);require(bool(mask.any()),'no supervised targets')
    per=F.cross_entropy(logits.transpose(1,2),y,ignore_index=-100,reduction='none')
    weights=mask.to(logits.dtype)*(1+(eos_weight-1)*y.eq(EOS).to(logits.dtype))
    return (per*weights).sum()/weights.sum()

def fixtures():
    """New deliberately artificial engineering fixtures only; never final eval."""
    rows=[]
    for i in range(48):
        # Distinct group and prompt per case. No external text or Nano data.
        split='train' if i<32 else 'smoke_validation'
        tag=f'F51X{i:03d}'
        rows.append({'id':tag,'group':tag,'split':split,'source':'foundation51-original-synthetic-engineering-only',
                     'prompt':f'Smoke marker {tag}: return code {i+700}.','answer':f'Code {i+700}.'})
    validate_fixtures(rows);return rows
def validate_fixtures(rows):
    require(len(rows)==48,'expected fixed synthetic fixture set')
    require(all(r['source']=='foundation51-original-synthetic-engineering-only' for r in rows),'unapproved source')
    for k in ('id','group','prompt'):
        vals=[norm(r[k]) for r in rows];require(len(vals)==len(set(vals)),'duplicate '+k)
    require(collections.Counter(r['split'] for r in rows)=={'train':32,'smoke_validation':16},'invalid split')
    require(all(r['id']==f'F51X{i:03d}' and r['group']==r['id'] and r['prompt']==f'Smoke marker F51X{i:03d}: return code {i+700}.' and r['answer']==f'Code {i+700}.' for i,r in enumerate(rows)),'fixture content changed')
def optimizer(model):return torch.optim.AdamW(model.parameters(),lr=.0005,foreach=False)
def train_steps(model,opt,rng,rows,tok,steps,start=0):
    validate_budget(start,steps)
    require(rows==[r for r in fixtures() if r['split']=='train'],'only exact approved synthetic training fixtures permitted')
    model.train();targets=ends=0;losses=[]
    for i in range(steps):
        x,y=collate([rng.choice(rows) for _ in range(4)],tok,model.config.context)
        opt.zero_grad(set_to_none=True);loss=objective(model(x),y)
        require(bool(torch.isfinite(loss)),'nonfinite loss');loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        targets+=int(y.ne(-100).sum());ends+=int(y.eq(EOS).sum());losses.append(float(loss.detach()))
    return {'updates':steps,'answer_target_exposures_including_eos':targets,'eos_target_exposures':ends,'losses':losses}
def validate_budget(start,steps):
    require(type(start)==int and type(steps)==int and start>=0 and steps>=1 and start+steps<=MAX_SMOKE_STEPS,'smoke update cap')
def save(path,m,o,rng,step,tok,fixture_hash):
    torch.save({'format':'flash-m0-smoke','config':asdict(m.config),'model':m.state_dict(),'optimizer':o.state_dict(),
                'sampler':rng.getstate(),'torch_rng':torch.get_rng_state(),'step':step,'tokenizer':tok.manifest(),'fixtures_sha256':fixture_hash},path)
def restore(path,fixture_hash):
    d=torch.load(path,map_location='cpu',weights_only=True)
    require(d['format']=='flash-m0-smoke' and d['fixtures_sha256']==fixture_hash,'checkpoint scope mismatch')
    require(type(d['step'])==int and 0<=d['step']<=MAX_SMOKE_STEPS,'invalid step')
    tok=Tokenizer.restore(d['tokenizer']);c=Config(**d['config']);require(c.vocab==tok.vocab,'vocab mismatch')
    m=Flash(c);m.load_state_dict(d['model'],strict=True);o=optimizer(m);o.load_state_dict(d['optimizer'])
    rng=random.Random();rng.setstate(d['sampler']);torch.set_rng_state(d['torch_rng'])
    return m,o,rng,d['step'],tok
def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

@torch.inference_mode()
def generate(model,tok,prompt,max_new=48):
    require(type(max_new)==int and 0<max_new<=256,'invalid generation cap')
    ids=[BOS,USER]+tok.encode(prompt)+[ASSISTANT];require(len(ids)<=model.config.context,'prompt exceeds context')
    model.eval();out=[];reason='budget'
    for _ in range(max_new):
        if len(ids)>model.config.context:reason='context';break
        z=model(torch.tensor([ids]))[0,-1].clone();z[[PAD,BOS,USER,ASSISTANT]]=-torch.inf
        require(bool(torch.isfinite(z[EOS:]).all()),'nonfinite logits')
        i=int(z.argmax())
        if i==EOS:reason='eos';break
        ids.append(i);out.append(i)
    return {'token_ids':out,'text':tok.decode(out,errors='replace'),'stop_reason':reason,'eos':reason=='eos'}
