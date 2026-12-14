"""F60 original synthetic position-copy experiment. Structured operands, not NL parsing.
Both independently initialized heads learn positions, EOS and reject. A composed
execution diagnostic splits explicit '+' programs and invokes the learned head.
No external corpus, no archived evaluation training."""
import collections,hashlib,itertools,json,pathlib,random,re,sys,time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from model import canonical,require,equal
from learn58 import fixtures58
from learn59 import fixtures as fixtures59
N=8;END=8;REJECT=9;START=10;STEPS=1000;REPLAY=20
PRIMS=('join','swap','first','last')
SEEN=('swap+first','swap+last')
UNSEEN=('first+swap','last+swap','swap+swap','first+last')
VOCAB=('<unk>','<pad>','join','swap','first','last','apply','to','please','now','invent','unknown','+')
WORDS={w:i for i,w in enumerate(VOCAB)}
def indices(op,n):
    s=list(range(n))
    for p in op.split('+'):
        if p=='join':pass
        elif p=='swap':s=s[::-1]
        elif p=='first':s=s[:1]
        elif p=='last':s=s[-1:]
        else:return [REJECT,END]
    return s+[END]
def row(id,panel,s,op,style=0):
    ins=op if style==0 else 'apply '+op+' to' if style==1 else 'please '+op+' now'
    ix=indices(op,len(s));a='?' if ix[0]==REJECT else ''.join(s[i] for i in ix[:-1])
    return dict(id=id,split=panel,symbols=s,group=''.join(sorted(s)),op=op,instruction=ins,prompt=ins+':'+','.join(s),answer=a,targets=ix)
def fixtures():
    rng=random.Random(60001);rows=[];used=set()
    specs=[('train','abcdefgh',(2,3,4),160,PRIMS+SEEN),('validation','abcdefgh',(2,3,4),32,PRIMS+SEEN),
      ('combinations','abcdefgh',(2,3,4),40,PRIMS+SEEN),('symbols','ijklmnop',(2,3,4),40,PRIMS+SEEN),
      ('wording','abcdefgh',(2,3,4),40,PRIMS),('length','abcdefgh',(5,6,7,8),40,PRIMS),
      ('composition','abcdefgh',(2,3,4),40,UNSEEN),('abstention','abcdefgh',(2,3,4),32,('multiply','rotate','guess','translate'))]
    for panel,alphabet,lengths,count,ops in specs:
        pool=[''.join(x) for n in lengths for x in itertools.combinations_with_replacement(alphabet,n) if ''.join(x) not in used]
        rng.shuffle(pool);require(len(pool)>=count,'fixture pool')
        for j,key in enumerate(pool[:count]):
            used.add(key);s=list(key);rng.shuffle(s);s=''.join(s)
            ks=ops if panel!='train' else (ops[j%len(ops)],ops[(j+3)%len(ops)],'invent' if j%2 else 'unknown')
            for k in ks:rows.append(row(f'F60-{len(rows)}',panel,s,k,2 if panel=='wording' else j%2 if panel=='train' else 0))
    require(len({r['prompt'] for r in rows})==len(rows),'duplicate prompts')
    groups={}
    for r in rows:require(groups.setdefault(r['group'],r['split'])==r['split'],'split leakage')
    return rows
def rehearsal():
    return [row('rehearsal-'+r['id'],'train',r['prompt'][-3]+r['prompt'][-1],r['op']) for r in fixtures58() if r['split']=='train']
def training(arm):
    a=[r for r in fixtures() if r['split']=='train']
    # A deterministic 1/4 replacement stream, not extra exposure.
    return a+rehearsal() if arm=='pointer-rehearsal' else a
def instruction(s):
    require(isinstance(s,str) and 0<len(s)<=64,'instruction bounds')
    words=re.findall(r'[a-z]+|\+',s.lower());require(0<len(words)<=8,'instruction tokens')
    return [WORDS.get(x,0) for x in words]+[1]*(8-len(words))
def batch(rows):
    ins=torch.tensor([instruction(r['instruction']) for r in rows])
    lens=torch.tensor([len(r['symbols']) for r in rows])
    width=max(len(r['targets']) for r in rows)
    y=torch.tensor([r['targets']+[-100]*(width-len(r['targets'])) for r in rows])
    prev=torch.cat([torch.full((len(rows),1),START),y[:,:-1].clamp_min(0)],1)
    return ins,lens,prev,y
class Copy(nn.Module):
    def __init__(self,arm):
        super().__init__();require(arm in ('slot','pointer','pointer-rehearsal'),'arm');self.arm=arm
        self.emb=nn.Embedding(len(VOCAB),16,padding_idx=1);self.enc=nn.Sequential(nn.Linear(8*16+1,96),nn.Tanh(),nn.Linear(96,64))
        self.prev=nn.Embedding(11,24);self.gru=nn.GRU(24+64,64,batch_first=True)
        if arm=='slot':self.out=nn.Linear(64,10)
        else:
            self.key=nn.Sequential(nn.Linear(4,64),nn.Tanh(),nn.Linear(64,64))
            self.query=nn.Linear(64,64);self.special=nn.Linear(64,2)
    def encode(self,ins,lens):
        return self.enc(torch.cat([self.emb(ins).flatten(1),lens[:,None].float()/N],1))
    def logits(self,h,lens):
        pos=torch.arange(N,device=h.device)[None,:].expand(len(lens),-1);last=lens[:,None]-1
        if self.arm=='slot':z=self.out(h)
        else:
            feat=torch.stack([pos.float()/N,(last-pos).float()/N,pos.float()/last.clamp_min(1),lens[:,None].expand_as(pos).float()/N],-1)
            keys=self.key(feat);z=torch.cat([self.query(h)@keys.transpose(1,2)/8,self.special(h)],-1)
        return torch.cat([z[:,:,:N].masked_fill(pos[:,None,:]>=lens[:,None,None],-1e4),z[:,:,N:]],-1)
    def forward(self,ins,lens,prev):
        c=self.encode(ins,lens);h,_=self.gru(torch.cat([self.prev(prev),c[:,None,:].expand(-1,prev.shape[1],-1)],-1))
        return self.logits(h,lens)
    def incremental(self,ins,lens,prev,state=None,context=None):
        c=self.encode(ins,lens) if context is None else context
        h,state=self.gru(torch.cat([self.prev(prev),c[:,None,:]],-1),state)
        return self.logits(h,lens),state,c
def choose(rng,arm,rows):
    if arm=='pointer-rehearsal':
        a=rows[:-len(rehearsal())];b=rows[-len(rehearsal()):]
        return [rng.choice(b if i<2 else a) for i in range(8)]
    return [rng.choice(rows) for _ in range(8)]
def init(arm):
    torch.manual_seed(60002);m=Copy(arm);return m,torch.optim.AdamW(m.parameters(),lr=.002,foreach=False),random.Random(60003)
def scope(arm):return hashlib.sha256(canonical(dict(arm=arm,fixtures=fixtures(),train=training(arm)))).hexdigest()
def advance(m,o,r,rows,start,end):
    require(rows==training(m.arm) and 0<=start<end<=STEPS,'training scope')
    counts=collections.Counter();losses=[];m.train()
    for _ in range(start,end):
        ins,lens,prev,y=batch(choose(r,m.arm,rows));o.zero_grad(set_to_none=True);z=m(ins,lens,prev)
        loss=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100);require(bool(torch.isfinite(loss)),'loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
        counts.update(positions=ins.numel()+len(lens)*N+prev.numel(),targets=int(y.ne(-100).sum()),eos=int(y.eq(END).sum()))
        losses.append(float(loss.detach()))
    return dict(counts),losses
def save(p,m,o,r,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=r.getstate(),torch_rng=torch.get_rng_state(),step=step,arm=m.arm,scope=scope(m.arm)),p)
def restore(p,arm,step):
    d=torch.load(p,weights_only=True,map_location='cpu');require(d['step']==step and d['arm']==arm and d['scope']==scope(arm),'checkpoint binding')
    m,o,r=init(arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);r.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,r
@torch.inference_mode()
def generate(m,ins,s,cache=True):
    require(isinstance(s,str) and 1<=len(s)<=N and s.isascii() and s.isalpha(),'structured operands')
    x=torch.tensor([instruction(ins)]);l=torch.tensor([len(s)]);p=[START];out=[];state=c=None;reason='budget'
    for _ in range(N+2):
        if cache:z,state,c=m.incremental(x,l,torch.tensor([[p[-1]]]),state,c)
        else:z=m(x,l,torch.tensor([p]))
        k=int(z[0,-1].argmax());p.append(k)
        if k==END:reason='eos';break
        out.append('?' if k==REJECT else s[k])
    return ''.join(out),reason,p[1:]
def execute(m,ins,s,composed=False,cache=True):
    if not composed or '+' not in ins:return generate(m,ins,s,cache)
    # Explicit program syntax only. No hard-coded operation output.
    parts=ins.split('+')
    if len(parts)>3 or not all(re.fullmatch('[a-z]+',p) for p in parts):return generate(m,ins,s,cache)
    trace=[]
    for p in parts:
        s,stop,seq=generate(m,p,s,cache);trace+=seq
        if stop!='eos' or not s or '?' in s or len(s)>N:return s,stop if len(s)<=N else 'invalid',trace
    return s,'eos',trace
@torch.inference_mode()
def score(m,rows,composed=False):
    m.eval();cases=[]
    for r in rows:
        a,stop,_=execute(m,r['instruction'],r['symbols'],composed)
        cases.append(dict(id=r['id'],actual=a,expected=r['answer'],stop=stop,exact=a==r['answer'] and stop=='eos',malformed=not(a=='?' or bool(a) and all(c in r['symbols'] for c in a) and len(a)<=N),false_abstention=a=='?' and r['answer']!='?'))
    return dict(count=len(cases),exact=sum(x['exact'] for x in cases),eos=sum(x['stop']=='eos' for x in cases),malformed=sum(x['malformed'] for x in cases),false_abstention=sum(x['false_abstention'] for x in cases),cases=cases)
def archived():
    a=[row('F58-'+r['id'],'archive58',r['prompt'][-3]+r['prompt'][-1],r['op']) for r in fixtures58() if r['split']=='holdout']
    b=[]
    for r in fixtures59():
        if r['split']=='train':continue
        z=row('F59-'+r['id'],'archive59-'+r['split'],r['symbols'],r['op'],2 if r['split']=='new_wording' else 0);b.append(z)
    return a+b
def evaluate(m):
    rows=fixtures()+archived()
    return {mode:{p:score(m,[r for r in rows if r['split']==p],mode=='composed') for p in sorted({r['split'] for r in rows})} for mode in ('direct','composed')}
def main(out,arm):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    m,o,r=init(arm);rows=training(arm);a,al=advance(m,o,r,rows,0,STEPS-REPLAY);save(out/'half.pt',m,o,r,STEPS-REPLAY)
    b,bl=advance(m,o,r,rows,STEPS-REPLAY,STEPS);save(out/'checkpoint.pt',m,o,r,STEPS)
    z,zo,zr=restore(out/'half.pt',arm,STEPS-REPLAY);c,cl=advance(z,zo,zr,rows,STEPS-REPLAY,STEPS);(out/'half.pt').unlink()
    require(b==c and bl==cl and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and r.getstate()==zr.getstate(),'recovery')
    save_file({k:v.detach().clone().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'))
    require(equal(load_file(str(out/'weights.safetensors')),m.state_dict()),'binary reload')
    report=dict(arm=arm,parameters=sum(p.numel() for p in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,primary={k:a[k]+b[k] for k in a},replay=c,losses=al+bl,recovery_bit_exact=True,scope=scope(arm),scores=evaluate(m),training_admission=0)
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'fixtures.json').write_bytes(canonical(fixtures()))
    print('FLASH60_ARM',json.dumps({k:v for k,v in report.items() if k not in ('scores','losses')}|{'scores':{mode:{p:{k:v for k,v in s.items() if k!='cases'} for p,s in ps.items()} for mode,ps in report['scores'].items()}}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
