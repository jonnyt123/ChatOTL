"""F62 bounded synthetic instruction classification, validation-only rejection.
No external data, no production route, no semantic dictionary at inference."""
import collections,hashlib,itertools,json,pathlib,random,sys,time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import primitive61 as prior
import copy60 as copy
from model import canonical,require,equal
from ledger54 import filehash
STEPS=1000;REPLAY=20;WIDTH=64;ARMS=('cnn','sequence','rehearsal')
PARENT_SLOT='7af1aa4e96a87c7cc82a1e9ba9b2f376d59d95b133e5cad9cbcd9d75557ae530'
PARENT_ROUTER='800c85184f4086197188e7b5acc3c4e1b5a3f66ea9d15e2491f27f77aafac9d4'
LEX={
 'train':(('join','keep','retain','copy','duplicate'),('swap','reverse','invert','flip','reorder backwards'),('first','head','initial','take the start','choose the beginning'),('last','tail','final','take the end','choose the ending')),
 'validation':(('maintain','leave unchanged'),('turn around','mirror'),('frontmost','opening item'),('endmost','closing item')),
 'test':(('preserve','leave intact','reproduce'),('backwards','back to front','read in reverse order'),('leading','select the earliest','pick the foremost'),('trailing','select the latest','pick the rearmost'))}
# 'duplicate' here means copy once, 'swap' means reverse, under this explicit task contract.
BAD={'train':('invent','unknown','multiply','translate','rotate','guess','shuffle','erase','compress','count','delete','calculate'),
 'validation':('average','encode','merge numerically','subtract','search','convert'),
 'test':('divide','encrypt','sing','compute','summarize','paint','sort','expand','square','measure','rename','spell')}
TEMPLATES={'train':('please {} now','perform {} on the list','I request that you {}','{} the given items','kindly {} these','can you {} this sequence'),
 'validation':('would you {} for me','your task is to {}','for this input, {}'),
 'test':('could you just {}','the desired action is to {}','on these items I need you to {}','what I want is to {}')}
def fixtures():
    out=[];seen=set()
    archive={r['text'].casefold():r for r in prior.router_rows()}
    def put(split,kind,text,label,lexical,template):
        key=text.casefold()
        if key in seen or key in archive:return
        require(0<len(text.encode())<=WIDTH,'length')
        seen.add(key);out.append(dict(id=f'R62-{len(out)}',split=split,kind=kind,text=text,label=label,lexical=lexical,template=template))
    for split in ('train','validation','test'):
        for label,words in enumerate(LEX[split]):
            for word in words:
                for j,t in enumerate(TEMPLATES[split]):put(split,'positive',t.format(word),label,word,f'{split}-positive-{j}')
        for word in BAD[split]:
            for j,t in enumerate(TEMPLATES[split]):put(split,'unsupported',t.format(word),4,word,f'{split}-positive-{j}')
        neg={'train':('do not {}','never {}','avoid trying to {}'),'validation':('you must not {}','refrain from {}'),'test':('please don’t {}','anything except {}','under no circumstances {}')}[split]
        conflict={'train':('both {} and {} simultaneously','{} or {} with no preference'),'validation':('either {} or {} without choosing',),'test':('I cannot decide between {} and {}','{} and {} at the same time')}[split]
        ambiguous={'train':('do something with these','choose whichever action','make this better'),'validation':('handle the sequence somehow','use your judgment'),'test':('do what seems appropriate','change things as needed','make a choice for me')}[split]
        for label,words in enumerate(LEX[split]):
            for word in words:
                for j,t in enumerate(neg):put(split,'negation',t.format(word),4,word,f'{split}-neg-{j}')
                other=LEX[split][(label+1)%4][0]
                for j,t in enumerate(conflict):put(split,'conflict',t.format(word,other),4,word+'|'+other,f'{split}-conflict-{j}')
        for j,t in enumerate(ambiguous):put(split,'ambiguity',t,4,'none',f'{split}-amb-{j}')
    # Same trained vocabulary but separately held-out template family.
    for label,words in enumerate(LEX['train']):
        for word in words:
            for j,t in enumerate(('the instruction for today is {}','on this occasion {} please')):
                put('template','positive',t.format(word),label,word,f'template-{j}')
    for word in BAD['train']:
        put('template','unsupported','the instruction for today is '+word,4,word,'template-0')
    for r in prior.router_rows():
        if r['split']=='train':continue
        out.append(dict(id='F61-'+r['id'],split='archive61',kind=r['split'],text=r['text'],label=r['label'],lexical='archive',template='archive'))
    require(len({r['text'].casefold() for r in out})==len(out),'duplicate')
    return out
def training(arm):
    a=[r for r in fixtures() if r['split']=='train']
    if arm=='rehearsal':
        a += [dict(id='rehearsal-'+r['id'],split='train',kind='rehearsal',text=r['text'],label=r['label'],lexical='archive',template='archive') for r in prior.router_rows() if r['split']=='train']
    return a
def choose(r,arm,data):
    if arm=='rehearsal':
        a=[x for x in data if x['kind']!='rehearsal'];b=[x for x in data if x['kind']=='rehearsal']
        return [r.choice(b if i<2 else a) for i in range(8)]
    return [r.choice(data) for _ in range(8)]
def encode(s):
    b=s.casefold().encode();require(0<len(b)<=WIDTH,'byte bounds')
    return [x+1 for x in b]+[0]*(WIDTH-len(b))
def batch(rows):return torch.tensor([encode(r['text']) for r in rows]),torch.tensor([r['label'] for r in rows])
class Sequence(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(257,32,padding_idx=0);self.conv=nn.Conv1d(32,48,3,padding=1);self.gru=nn.GRU(48,48,batch_first=True,bidirectional=True);self.head=nn.Linear(192,5)
    def forward(self,x):
        mask=x.ne(0);z=F.gelu(self.conv(self.emb(x).transpose(1,2))).transpose(1,2)
        packed=nn.utils.rnn.pack_padded_sequence(z,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.gru(packed);h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=x.shape[1])
        return self.head(torch.cat([h.masked_fill(~mask[:,:,None],-1e4).amax(1),(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]],1))
def scope(arm):return hashlib.sha256(canonical(dict(arm=arm,fixtures=fixtures(),train=training(arm)))).hexdigest()
def init(arm):
    require(arm in ARMS,'arm');torch.manual_seed(62002);m=prior.Router() if arm=='cnn' else Sequence()
    return m,torch.optim.AdamW(m.parameters(),lr=.002,foreach=False),random.Random(62003)
def advance(m,o,r,arm,data,start,end):
    require(data==training(arm) and 0<=start<end<=STEPS,'scope');m.train();losses=[]
    for _ in range(start,end):
        x,y=batch(choose(r,arm,data));o.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x),y);require(bool(torch.isfinite(loss)),'loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return dict(positions=(end-start)*8*WIDTH,targets=(end-start)*8),losses
def save(path,m,o,r,arm,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=r.getstate(),torch_rng=torch.get_rng_state(),step=step,arm=arm,scope=scope(arm)),path)
def restore(path,arm,step=STEPS):
    d=torch.load(path,weights_only=True,map_location='cpu');require(d['scope']==scope(arm) and d['step']==step and d['arm']==arm,'checkpoint scope')
    m,o,r=init(arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);r.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,r
@torch.inference_mode()
def probabilities(m,data):
    m.eval()
    # Same single-request shape for both archived and new models.
    return [m(torch.tensor([encode(r['text'])]))[0].softmax(0).tolist() for r in data]
def predict(probs,threshold):
    k=max(range(5),key=lambda i:probs[i])
    return k if k<4 and probs[k]>=threshold else 4
def metrics(data,probs,threshold):
    pred=[predict(p,threshold) for p in probs]
    valid=sum(r['label']<4 for r in data);invalid=len(data)-valid
    false_accept=sum(r['label']==4 and k<4 for r,k in zip(data,pred))
    false_reject=sum(r['label']<4 and k==4 for r,k in zip(data,pred))
    wrong=sum(r['label']<4 and k<4 and r['label']!=k for r,k in zip(data,pred))
    return dict(count=len(data),valid=valid,invalid=invalid,exact=sum(r['label']==k for r,k in zip(data,pred)),accepted=sum(k<4 for k in pred),false_accept=false_accept,false_reject=false_reject,wrong_accepted=wrong)
def calibrate(data,probs):
    require(data and all(r['split']=='validation' for r in data) and len(data)==len(probs),'validation only')
    grid=[0.,.5,.6,.7,.8,.9,.95,.98,.99,.995,.999,1.01]
    # Fixed asymmetric cost, chosen before training. Reject-all is an explicit candidate.
    table=[dict(threshold=t,**metrics(data,probs,t)) for t in grid]
    chosen=min(table,key=lambda z:(3*(z['false_accept']+z['wrong_accepted'])+z['false_reject'],-z['exact'],z['threshold']))
    return chosen['threshold'],table
@torch.inference_mode()
def evaluate(m,slot):
    data=fixtures();probs=probabilities(m,data)
    val=[r for r in data if r['split']=='validation'];vp=[q for r,q in zip(data,probs) if r['split']=='validation']
    threshold,table=calibrate(val,vp);result={}
    for split in sorted({r['split'] for r in data}):
        a=[r for r in data if r['split']==split];b=[q for r,q in zip(data,probs) if r['split']==split]
        cases=[]
        for j,(r,q) in enumerate(zip(a,b)):
            k=predict(q,threshold);s=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
            expected='?' if r['label']==4 else ''.join(s[i] for i in copy.indices(prior.PRIMS[r['label']],len(s))[:-1])
            actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],s)[:2]
            cases.append(dict(id=r['id'],kind=r['kind'],label=r['label'],raw=predict(q,0),route=k,expected=expected,actual=actual,stop=stop,exact=actual==expected and stop in ('router_reject','eos')))
        result[split]=dict(raw=metrics(a,b,0),calibrated=metrics(a,b,threshold),end_to_end_exact=sum(c['exact'] for c in cases),execution_eos=sum(c['stop']=='eos' for c in cases),cases=cases)
    return dict(threshold=threshold,validation_grid=table,panels=result)
def parents(root):
    root=pathlib.Path(root);a=root/'slot/checkpoint.pt';b=root/'router/checkpoint.pt'
    require(filehash(a)==PARENT_SLOT and filehash(b)==PARENT_ROUTER,'frozen parents')
    return prior.restore(a,'slot')[0].eval(),prior.restore(b,'router')[0].eval()
def main(parent,out,arm):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    slot,frozen=parents(parent)
    if arm=='frozen':d=dict(arm=arm,primary_updates=0,replay_updates=0,evaluation=evaluate(frozen,slot))
    else:
        m,o,r=init(arm);data=training(arm);a,al=advance(m,o,r,arm,data,0,STEPS-REPLAY);save(out/'half.pt',m,o,r,arm,STEPS-REPLAY)
        b,bl=advance(m,o,r,arm,data,STEPS-REPLAY,STEPS);save(out/'checkpoint.pt',m,o,r,arm,STEPS)
        z,zo,zr=restore(out/'half.pt',arm,STEPS-REPLAY);c,cl=advance(z,zo,zr,arm,data,STEPS-REPLAY,STEPS);(out/'half.pt').unlink()
        require(b==c and bl==cl and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and r.getstate()==zr.getstate(),'recovery')
        save_file({k:v.detach().clone().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));require(equal(load_file(str(out/'weights.safetensors')),m.state_dict()),'reload')
        d=dict(arm=arm,parameters=sum(p.numel() for p in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,primary={k:a[k]+b[k] for k in a},replay=c,losses=al+bl,recovery_bit_exact=True,scope=scope(arm),evaluation=evaluate(m,slot))
    d['training_admission']=0;(out/'benchmark.json').write_text(json.dumps(d,indent=2)+'\n');(out/'fixtures.json').write_bytes(canonical(fixtures()))
    print('FLASH62',arm,json.dumps({k:{a:b for a,b in v.items() if a!='cases'} for k,v in d['evaluation']['panels'].items()}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
