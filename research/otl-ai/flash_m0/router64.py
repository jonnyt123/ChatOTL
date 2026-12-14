"""Foundation64: contextual byte attention, supervised contrastive semantic embeddings.
Synthetic only. Original context charter unchanged; router uses 64 byte positions.
No pretrained third-party model or real conversational admission."""
import hashlib,json,pathlib,random,sys,time,resource
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import continue63 as c
import router63 as r
import router62 as old
from model import canonical,require,equal
from ledger54 import filehash
from contextlib import contextmanager
STEPS=4000
REPLAY=20
WIDTH=64
BATCH=16
ARMS=('cnn','attention','contrastive')
PARENT='d58aac7bce0bd78772b7fa6a3f0bb2ede0f08946'
AUDIT='911f1dca861fc3bdf87171cf1840bda09973f335a2643f100668bac6047ab137'
# Author-generated explicit task semantics. Whole phrase families split before generation.
LEX={
 'train':(('emit all values in input order','keep the list exactly as it is','return each value without rearranging','output items in their original order','repeat all values as presented','leave the ordering untouched','copy entries in sequence','give the same sequence back'),('emit values in reversed order','start with the final value and go back','output the list in opposite order','read the entries from right to left','give the sequence backwards','reverse positions of all values','return values in last to first order','turn the sequence end for end'),('emit only the initial value','give the element that starts the list','return the entry before all others','extract the value in position one','pick the item nearest the start','output just the opening element','take the first of the supplied values','select the entry at the left edge'),('emit only the terminal value','give the element that ends the list','return the entry after all others','extract the value at the final index','pick the item nearest the finish','output just the closing element','take the last of the supplied values','select the entry at the right edge')),
 'validation':(('return the entire list as provided',),('list each value from end to beginning',),('give the element at the outset',),('give the element at the conclusion',)),
 'test':(('restate the supplied ordering','relay the unmodified sequence'),('enumerate entries in reverse progression','traverse from the finish toward the start'),('isolate the foremost element','retrieve the value preceding the rest'),('isolate the hindmost element','retrieve the value succeeding the rest'))}
T={'train':('{}','please {}','could you {}','for these values {}','task: {}','kindly {}','now {}','I need you to {}'), 'validation':('your assignment: {}','please proceed to {}'), 'test':('given the following input {}','what I want is to {}','for the supplied list {}')}
BAD={'train':('sum all values','alphabetize the entries','randomize the ordering','remove repeated items','convert into hexadecimal','translate into French','replace each value with zero','calculate the average'),'validation':('compute the range','calculate a product'),'test':('interleave two sequences','convert to binary','compute the variance')}
def fixtures():
    history=c.fixtures()
    # Include all previous train and holdout strings in exact exclusion set.
    blocked={x['text'].casefold() for x in history+r.fixtures()+old.fixtures()+r.prior.router_rows()}
    seen=set(blocked);rows=[]
    def put(s,text,y,kind,op,pol,amb,pair,lex,template):
        key=text.casefold()
        if key in seen or len(key.encode())>WIDTH:return
        seen.add(key);rows.append(dict(split=s,text=text,label=y,kind=kind,op=op,pol=pol,amb=amb,pair=pair,lex=lex,template=template))
    for s,l,t in [('train','train','train'),('validation','validation','validation'),('lexical','test','train'),('template','train','test'),('combined','test','test')]:
        for op,words in enumerate(LEX[l]):
            for w in words:
                for i,fmt in enumerate(T[t]):
                    pair=s+'/'+w+'/'+str(i)
                    put(s,fmt.format(w),op,'positive',op,0,0,pair,w,fmt)
                    for neg in ('do not '+w,'never '+w):
                        put(s,fmt.format(neg),4,'negative',op,1,0,pair,w,fmt)
                    # Ambiguous choice rather than a sequential instruction.
                    other=('copy','reverse','take first','take last')[(op+1)%4]
                    put(s,fmt.format(w+' or '+other),4,'conflict',-1,0,1,pair,w,fmt)
        for w in BAD[l]:
            for i,fmt in enumerate(T[t]):put(s,fmt.format(w),4,'unsupported',4,0,0,s+'/bad/'+w+str(i),w,fmt)
        for w in ('use an unspecified operation','choose any action','do something suitable'):
            for i,fmt in enumerate(T[t]):put(s,fmt.format(w),4,'ambiguity',4,0,1,s+'/amb/'+w+str(i),w,fmt)
    for x in history:
        if x['split']!='train':
            rows.append(dict(x,split=x['split'] if x['split'].startswith('archive') else 'archive63expanded-'+x['split']))
    return rows
def training():
    a=[x for x in fixtures() if x['split']=='train'];b,_=c.training()
    # Rehearsal limited to previous actual training rows, not previous test data.
    b=b+[x for x in r.fixtures() if x['split']=='train']
    held={x['text'].casefold() for x in fixtures() if x['split']!='train'}
    require(not held&{x['text'].casefold() for x in a+b},'holdout leakage')
    return a,b
def pools():
    a,b=training()
    return [[x for x in a if x['label']==i] for i in range(5)],[[x for x in b if x['label']==i] for i in range(5)]
def sample_half(rng,p):
    a,b=p
    # Two independently sampled positives per operator over two batches.
    valid=[rng.choice(a[i]) for i in range(4)]
    neg=[]
    for x in valid:
        matched=[z for z in a[4] if z['pair']==x['pair']]
        neg.append(rng.choice(matched or a[4]))
    for i,k in [(2,'unsupported'),(3,'ambiguity')]:
        neg[i]=rng.choice([z for z in a[4] if z['kind']==k])
    if rng.random()<.35:
        k=rng.randrange(4);valid[k]=rng.choice(b[k]);neg[k]=rng.choice(b[4])
    return valid+neg
def sample(rng,p):
    # Same sampling and exposure across arms. Two positives per operator
    # plus matched rejection contrasts, ensuring nontrivial contrastive pairs.
    a=sample_half(rng,p);b=sample_half(rng,p)
    for i in range(4):
        if a[i]['text']==b[i]['text']:
            candidates=[z for z in p[0][i] if z['text']!=a[i]['text']]
            b[i]=rng.choice(candidates)
    return a+b
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(257,48,padding_idx=0);self.pos=nn.Parameter(torch.zeros(1,WIDTH,48))
        self.conv=nn.Conv1d(48,48,5,padding=2)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(48,4,96,dropout=0.,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(96)
        self.semantic=nn.Linear(96,32)
        self.op=nn.Linear(32,5);self.pol=nn.Linear(96,2);self.amb=nn.Linear(96,2)
        self.route=nn.Sequential(nn.Linear(41,48),nn.GELU(),nn.Linear(48,5))
    def features(self,x):
        mask=x.ne(0);h=self.emb(x);h=h+F.gelu(self.conv(h.transpose(1,2))).transpose(1,2)+self.pos[:,:x.shape[1]]
        h=self.encoder(h,src_key_padding_mask=~mask)
        z=self.norm(torch.cat([h.masked_fill(~mask[:,:,None],-1e4).amax(1),(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]],1))
        sem=F.normalize(self.semantic(z),dim=1)
        a,b,d=self.op(sem),self.pol(z),self.amb(z)
        return self.route(torch.cat([sem,a.softmax(1),b.softmax(1),d.softmax(1)],1)),a,b,d,sem
    def forward(self,x):return self.features(x)[0]
def init(arm):
    torch.manual_seed(64001)
    m=r.Factor(False) if arm=='cnn' else Attention()
    return m,torch.optim.AdamW(m.parameters(),lr=.001,foreach=False),random.Random(64002)
def contrastive(z,y):
    # Pair each operator with its explicit positive and negative paraphrases.
    # Unsupported and ambiguous examples do not receive operator embedding labels.
    mask=y.ge(0)&y.lt(4);z=z[mask];y=y[mask]
    if len(y)<2:return z.sum()*0
    logits=z@z.T/.15;diag=torch.eye(len(y),dtype=torch.bool)
    positives=y[:,None].eq(y[None,:])&~diag
    good=positives.any(1)
    if not good.any():return z.sum()*0
    logp=logits-logits.masked_fill(diag,-1e4).logsumexp(1,keepdim=True)
    return -(logp.masked_fill(~positives,0).sum(1)[good]/positives.sum(1)[good]).mean()
def advance(m,o,rng,arm,p,n):
    losses=[];m.train()
    for _ in range(n):
        rows=sample(rng,p);x,y=old.batch(rows);o.zero_grad(set_to_none=True)
        out,*heads=m.features(x);loss=F.cross_entropy(out,y)
        for key,h in zip(('op','pol','amb'),heads[:3]):
            target=torch.tensor([z[key] for z in rows]);mask=target.ge(0)
            if mask.any():loss=loss+.35*F.cross_entropy(h[mask],target[mask])
        if arm=='contrastive':loss=loss+.25*contrastive(heads[3],torch.tensor([z['op'] for z in rows]))
        require(bool(torch.isfinite(loss)),'finite loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return losses
def scope():
    return hashlib.sha256(canonical(dict(fixtures=fixtures(),training=training(),parent=PARENT,audit=AUDIT,steps=STEPS,replay=REPLAY))).hexdigest()
def save(path,m,o,rng,arm,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=scope()),path)
def restore(path,arm,step):
    d=torch.load(path,weights_only=True,map_location='cpu')
    require(d['arm']==arm and d['step']==step and d['scope']==scope(),'scope')
    m,o,rng=init(arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);rng.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,rng
def evaluate(m,slot):
    rows=fixtures()
    with c.replacement('fixtures',lambda:rows):
        e=r.evaluate(m,slot);return e,r.parity(m,e)
def authenticate(audit,previous):
    require(filehash(audit)==AUDIT,'F63 final audit pin')
    a=json.loads(pathlib.Path(audit).read_text())
    require(a['primary_updates']==18000 and a['replay_updates']==120 and a['positions']==9277440 and a['promotion']=='blocked' and a['optimizer_updates']==0 and a['training_admission']==0,'F63 closed scope')
    require(all(not a['reports'][x]['qualification']['qualified'] for x in ('continue','factor','compose')),'parent disposition')
    root=pathlib.Path(previous)
    hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./');q=pathlib.Path(n)
        require(not q.is_absolute() and '..' not in q.parts and n not in hashes,'parent manifest')
        require(filehash(root/q)==h,'parent hash');hashes[n]=h
    require(len(hashes)==13 and set(hashes)=={str(q.relative_to(root)) for q in root.rglob('*') if q.is_file()}-{'SHA256SUMS'},'parent coverage')
def main(parent,previous,audit,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);cap=min([3600]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    authenticate(audit,previous);slot,frozen=old.parents(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    p=pools();require(all(p[0]) and all(p[1]),'empty class')
    (out/'fixtures.json').write_bytes(canonical(fixtures()))
    ledger=[]
    # Matched fresh initialization for all three trained architectures.
    # The independently retained F63 factorized checkpoint is an additional frozen control.
    m,_,_=c.restore(pathlib.Path(previous)/'factor/checkpoint.pt','factor',frozen,6000)
    require(equal(load_file(str(pathlib.Path(previous)/'factor/weights.safetensors')),m.state_dict()),'frozen control binary')
    start=time.process_time();e,inf=evaluate(m,slot)
    (out/'frozen.json').write_text(json.dumps(dict(evaluation=e,inference=inf,primary_updates=0,replay_updates=0,cpu_seconds=time.process_time()-start,training_admission=0),indent=2))
    for arm in ARMS:
        start=time.process_time();d=out/arm;d.mkdir();m,o,rng=init(arm)
        advance(m,o,rng,arm,p,STEPS-REPLAY);save(d/'recovery.pt',m,o,rng,arm,STEPS-REPLAY)
        a=advance(m,o,rng,arm,p,REPLAY);save(d/'checkpoint.pt',m,o,rng,arm,STEPS)
        z,zo,zr=restore(d/'recovery.pt',arm,STEPS-REPLAY);b=advance(z,zo,zr,arm,p,REPLAY)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and rng.getstate()==zr.getstate(),'recovery')
        (d/'recovery.pt').unlink();save_file({k:v.detach().clone().contiguous() for k,v in m.state_dict().items()},str(d/'weights.safetensors'))
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        e,inf=evaluate(m,slot);cpu=time.process_time()-start
        report=dict(arm=arm,scope=scope(),parameters=sum(v.numel() for v in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,positions=(STEPS+REPLAY)*BATCH*WIDTH,cpu_seconds=cpu,recovery_bit_exact=True,evaluation=e,inference=inf,training_admission=0)
        (d/'benchmark.json').write_text(json.dumps(report,indent=2));ledger.append({k:report[k] for k in ('arm','primary_updates','replay_updates','positions','cpu_seconds')})
        print('F64',arm,json.dumps(dict(gate=e['semantic_gate'],inference=inf,panels={k:v['calibrated'] for k,v in e['panels'].items()})),flush=True)
    require(len(ledger)==3 and sum(x['primary_updates'] for x in ledger)<=24000 and sum(x['positions'] for x in ledger)<=49152000 and sum(x['cpu_seconds'] for x in ledger)<=43200,'budget')
    (out/'ledger.json').write_text(json.dumps(ledger,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
