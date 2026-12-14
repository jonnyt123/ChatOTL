"""F61 synthetic complete-domain primitive learning and separate raw instruction routing.
No external corpus. No archived holdouts in training. Output semantics learned;
explicit orchestration and operand extraction are not learned reasoning.
"""
import collections,hashlib,itertools,json,pathlib,random,re,sys,time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from model import canonical,require,equal
import copy60 as old
N=8;END=8;REJECT=9;START=10;STEPS=1000;REPLAY=20
PRIMS=old.PRIMS
ARMS=('slot','pointer','relative','router')
# The router learns whole instruction classes; no operation lookup at inference.
TRAIN_WORDS=(('join','keep','retain'),('swap','reverse','invert'),('first','head','initial'),('last','tail','final'))
TEST_WORDS=(('preserve',),('backwards',),('leading',),('trailing',))
TRAIN_BAD=('invent','unknown','multiply','translate','rotate','guess','shuffle','erase')
TEST_BAD=('divide','encrypt','sing','compute','summarize','paint','sort','expand')
def rows():
    rng=random.Random(61001);out=[]
    # Entire old operand multisets excluded case-insensitively, including adapted archives.
    used={''.join(sorted(r['symbols'].lower())) for r in old.fixtures()+old.archived()}
    for split,alphabet,count in [('train','qrstuvwx',24),('validation','qrstuvwx',4),('fresh','qrstuvwx',4),('novel_symbols','yzabcdef',4),('composition','qrstuvwx',4),('rejection','qrstuvwx',4)]:
        for n in range(1,9):
            # Length-one strings have limited group cardinality; use distinct alphabets
            # per panel for that length. Keep train alphabet separate from novel-symbol panel.
            alpha={'train':'qrstuvwx','validation':'QRS','fresh':'TUV','novel_symbols':'yz','composition':'WX','rejection':'YZ'}[split] if n==1 else alphabet
            # Case-sensitive one-symbol groups, with exact prior group exclusions.
            pool=[''.join(s) for s in itertools.combinations_with_replacement(alpha,n)]
            rng.shuffle(pool)
            selected=[]
            for k in pool:
                if k in used or k.lower() in used:continue
                used.add(k);selected.append(k)
                if len(selected)>=count:break
            for k in selected:
                s=list(k);rng.shuffle(s);s=''.join(s)
                ops=PRIMS+('invent','unknown','zzunknown') if split=='train' else ('first+swap','last+swap','swap+swap','first+last','swap+first+join','join+swap+last') if split=='composition' else TEST_BAD if split=='rejection' else PRIMS
                for op in ops:
                    r=old.row(f'F61-{len(out)}',split,s,op)
                    # Unknown word ID must actually be supervised.
                    out.append(r)
    require({len(r['symbols']) for r in out if r['split']=='train'}==set(range(1,9)),'complete train lengths')
    groups={}
    for r in out:require(groups.setdefault(r['group'],r['split'])==r['split'],'group leakage')
    require(len({r['prompt'] for r in out})==len(out),'duplicate')
    return out
def router_rows():
    a=[]
    def put(split,text,label):a.append(dict(id=f'R{len(a)}',split=split,text=text,label=label))
    for i,words in enumerate(TRAIN_WORDS):
        for w in words:
            for t in ('{}','apply {}','please {} now','perform {}','{} the sequence','kindly {}'):
                put('train',t.format(w),i)
        for w in words:
            for t in ('could you {}','I want you to {}'):
                put('wording',t.format(w),i)
        for w in TEST_WORDS[i]:
            for t in ('{}','please {}','perform {}'):put('synonym',t.format(w),i)
    for w in TRAIN_BAD:
        for t in ('{}','apply {}','please {} now','perform {}','{} the sequence','kindly {}'):put('train',t.format(w),4)
    for w in TEST_BAD:
        for t in ('{}','please {}','could you {}'):put('unsupported',t.format(w),4)
    require(len({r['text'].casefold() for r in a})==len(a),'router overlap')
    return a
class Relative(old.Copy):
    """Shared relative position scoring with explicit previous-position features.
    All lengths 1..8 supervised; no claim of extrapolation beyond the cap."""
    def __init__(self):
        super().__init__('pointer')
        self.prev=nn.Embedding(11,24)
        self.key=nn.Sequential(nn.Linear(4,64),nn.Tanh(),nn.Linear(64,64))
        self.transition=nn.Sequential(nn.Linear(5,32),nn.Tanh(),nn.Linear(32,1))
    def extra(self,h,lens,prev):
        z=super().logits(h,lens)
        pos=torch.arange(N)[None,None,:].expand(len(lens),prev.shape[1],-1)
        p=prev[:,:,None].expand_as(pos);last=(lens[:,None,None]-1).expand_as(pos)
        f=torch.stack([(pos-p).float()/N,(last-pos).float()/N,pos.float()/N,p.eq(START).float(),p.eq(REJECT).float()],-1)
        return torch.cat([z[:,:,:N]+self.transition(f).squeeze(-1),z[:,:,N:]],-1)
    def forward(self,ins,lens,prev):
        c=self.encode(ins,lens);h,_=self.gru(torch.cat([self.prev(prev),c[:,None,:].expand(-1,prev.shape[1],-1)],-1))
        return self.extra(h,lens,prev)
    def incremental(self,ins,lens,prev,state=None,context=None):
        c=self.encode(ins,lens) if context is None else context
        h,state=self.gru(torch.cat([self.prev(prev),c[:,None,:]],-1),state)
        return self.extra(h,lens,prev),state,c
class Router(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(257,32,padding_idx=0);self.conv=nn.Conv1d(32,64,3,padding=1);self.head=nn.Linear(128,5)
    def forward(self,x):
        h=F.gelu(self.conv(self.emb(x).transpose(1,2)));mask=x.ne(0)[:,None,:]
        return self.head(torch.cat([h.masked_fill(~mask,-1e4).amax(-1),(h*mask).sum(-1)/mask.sum(-1).clamp_min(1)],1))
def encode_text(s):
    require(isinstance(s,str) and 0<len(s.encode())<=64,'instruction bounds')
    b=[x+1 for x in s.lower().encode()];return b+[0]*(64-len(b))
def rbatch(rows):return torch.tensor([encode_text(r['text']) for r in rows]),torch.tensor([r['label'] for r in rows])
def scope(arm):return hashlib.sha256(canonical(dict(arm=arm,fixtures=router_rows() if arm=='router' else rows()))).hexdigest()
def init(arm):
    require(arm in ARMS,'arm');torch.manual_seed(61002)
    m=Router() if arm=='router' else Relative() if arm=='relative' else old.Copy(arm)
    return m,torch.optim.AdamW(m.parameters(),lr=.002,foreach=False),random.Random(61003)
def train_rows(arm):return [r for r in (router_rows() if arm=='router' else rows()) if r['split']=='train']
def advance(m,o,r,arm,data,start,end):
    require(data==train_rows(arm) and 0<=start<end<=STEPS,'scope');m.train();c=collections.Counter();losses=[]
    for _ in range(start,end):
        selected=[r.choice(data) for _ in range(8)];o.zero_grad(set_to_none=True)
        if arm=='router':
            x,y=rbatch(selected);loss=F.cross_entropy(m(x),y);c.update(positions=x.numel(),targets=y.numel(),eos=0)
        else:
            x,l,p,y=old.batch(selected);loss=F.cross_entropy(m(x,l,p).transpose(1,2),y,ignore_index=-100)
            c.update(positions=x.numel()+len(l)*N+p.numel(),targets=int(y.ne(-100).sum()),eos=int(y.eq(END).sum()))
        require(bool(torch.isfinite(loss)),'loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return dict(c),losses
def save(p,m,o,r,arm,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=r.getstate(),torch_rng=torch.get_rng_state(),step=step,arm=arm,scope=scope(arm)),p)
def restore(p,arm,step=STEPS):
    d=torch.load(p,weights_only=True,map_location='cpu');require(d['scope']==scope(arm) and d['step']==step and d['arm']==arm,'checkpoint')
    m,o,r=init(arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);r.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,r
@torch.inference_mode()
def route(m,text):return int(m(torch.tensor([encode_text(text)]))[0].argmax())
@torch.inference_mode()
def evaluate(m,arm):
    m.eval()
    if arm=='router':
        data=router_rows();result={}
        for split in sorted({r['split'] for r in data}):
            cases=[dict(id=r['id'],expected=r['label'],actual=route(m,r['text'])) for r in data if r['split']==split]
            result[split]=dict(count=len(cases),exact=sum(c['expected']==c['actual'] for c in cases),false_reject=sum(c['actual']==4 and c['expected']!=4 for c in cases),cases=cases)
        return result
    data=rows()+[r for r in old.fixtures() if r['split']!='train']+old.archived()
    # Distinct labels for F60 archive, retaining all original predictions as historical evidence.
    for r in data:
        if r['id'].startswith('F60-'):r['split']='archive60-'+r['split']
    return {mode:{p:old.score(m,[r for r in data if r['split']==p],mode=='composed') for p in sorted({r['split'] for r in data})} for mode in ('direct','composed')}
def main(out,arm):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    m,o,r=init(arm);data=train_rows(arm);a,al=advance(m,o,r,arm,data,0,STEPS-REPLAY);save(out/'half.pt',m,o,r,arm,STEPS-REPLAY)
    b,bl=advance(m,o,r,arm,data,STEPS-REPLAY,STEPS);save(out/'checkpoint.pt',m,o,r,arm,STEPS)
    z,zo,zr=restore(out/'half.pt',arm,STEPS-REPLAY);c,cl=advance(z,zo,zr,arm,data,STEPS-REPLAY,STEPS);(out/'half.pt').unlink()
    require(b==c and bl==cl and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and r.getstate()==zr.getstate(),'recovery')
    save_file({k:v.detach().clone().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));require(equal(load_file(str(out/'weights.safetensors')),m.state_dict()),'binary reload')
    d=dict(arm=arm,parameters=sum(p.numel() for p in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,primary={k:a[k]+b[k] for k in a},replay=c,losses=al+bl,recovery_bit_exact=True,scope=scope(arm),scores=evaluate(m,arm),training_admission=0)
    (out/'benchmark.json').write_text(json.dumps(d,indent=2)+'\n');(out/'fixtures.json').write_bytes(canonical(router_rows() if arm=='router' else rows()))
    print('FLASH61_ARM',arm,d['parameters'],d['primary'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
