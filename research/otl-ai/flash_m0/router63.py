"""Foundation63: bounded synthetic semantic experiment, never production admission."""
import json,random,sys,pathlib,hashlib,time,resource
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import router62 as old
import primitive61 as prior
import copy60 as copy
from model import canonical,require,equal
STEPS=2000
REPLAY=20
ARMS=('continue','factor','compose')
WIDTH=64
LEX={
 'train':(('copy','keep unchanged','retain','preserve order'),('reverse','flip order','invert order','read backwards'),('take first','select head','choose initial item','pick beginning'),('take last','select tail','choose final item','pick ending')),
 'validation':(('keep intact',),('reverse sequence',),('select initial',),('select final',)),
 'test':(('reproduce unchanged','maintain sequence'),('read from end','back to front'),('pick foremost','choose earliest'),('pick rearmost','choose latest'))}
BAD={'train':('sort','count','multiply','encrypt'), 'validation':('translate',), 'test':('divide','summarize')}
T={
 'train':('please {}','{} these items','I need you to {}','perform this: {}'),
 'validation':('would you {}','your job is to {}'),
 'test':('on this occasion {}','the desired action is {}')}
# No semantic feature extraction at inference; these are supervised fixture labels.
def fixtures():
    archive=[dict(text=x['text'],label=x['label'],split='archive61',kind='archive',op=-1,pol=-1,amb=-1) for x in prior.router_rows() if x['split']!='train']
    legacy={x['text'].casefold() for x in old.fixtures()}|{x['text'].casefold() for x in prior.router_rows()}
    seen=set(legacy);out=[]
    def add(s,t,y,k,op,pol,amb,pair):
        if t.casefold() in seen:return
        require(len(t.encode())<=WIDTH,'width');seen.add(t.casefold())
        out.append(dict(split=s,text=t,label=y,kind=k,op=op,pol=pol,amb=amb,pair=pair))
    for split,l,t in [('train','train','train'),('validation','validation','validation'),('lexical','test','train'),('template','train','test'),('combined','test','test')]:
        for op,words in enumerate(LEX[l]):
            for w in words:
                for i,fmt in enumerate(T[t]):
                    pair=split+'/'+w+'/'+str(i)
                    add(split,fmt.format(w),op,'positive',op,0,0,pair)
                    add(split,fmt.format('do not '+w),4,'negation',op,1,0,pair)
                    other=LEX[l][(op+1)%4][0]
                    add(split,fmt.format(w+' or '+other),4,'conflict',op,0,1,pair)
        for w in BAD[l]:
            for i,fmt in enumerate(T[t]):add(split,fmt.format(w),4,'unsupported',4,0,0,split+'/'+w+'/'+str(i))
        for i,fmt in enumerate(T[t]):add(split,fmt.format('something unspecified'),4,'ambiguity',4,0,1,split+'/amb/'+str(i))
    for x in old.fixtures():
        if x['split']!='train' and x['split']!='archive61':
            archive.append(dict(text=x['text'],label=x['label'],split='archive62-'+x['split'],kind=x['kind'],op=-1,pol=-1,amb=-1))
    return out+archive
def data():
    rows=[x for x in fixtures() if x['split']=='train']
    return rows
def pools():
    rows=data()
    return [[x for x in rows if x['label']==i] for i in range(5)]
def sampler(r,arm,p):
    # 4 valid / 4 invalid; one valid for each operator.
    a=[r.choice(p[i]) for i in range(4)]
    # Matched negative contrasts when present, then stratified negative kinds.
    negatives=p[4]
    for row in a:
        matched=[x for x in negatives if x['pair']==row['pair']]
        a2=matched or negatives
        if row is a[0]: b=[r.choice(a2)]
        else:b.append(r.choice(a2))
    if arm=='compose':
        legacy=[x for x in prior.router_rows() if x['split']=='train']
        for pos,valid in [(0,True),(4,False)]:
            x=r.choice([x for x in legacy if (x['label']<4)==valid])
            if pos==0:
                x=r.choice([x for x in legacy if x['label']==a[0]['label']])
                a[0]=dict(x,op=x['label'],pol=0,amb=0)
            else:b[0]=dict(x,op=-1,pol=-1,amb=-1)
    # Include unsupported and ambiguous examples, not only paired negation.
    for i,kind in [(2,'unsupported'),(3,'ambiguity')]:
        q=[x for x in negatives if x['kind']==kind]
        if q:b[i]=r.choice(q)
    return a+b
class Factor(nn.Module):
    def __init__(self,compose=False):
        super().__init__();self.compose=compose
        self.emb=nn.Embedding(257,32,padding_idx=0)
        self.conv=nn.Conv1d(32,64,5,padding=2)
        self.seq=nn.GRU(64,32,batch_first=True,bidirectional=True) if compose else None
        self.op=nn.Linear(128,5);self.pol=nn.Linear(128,2);self.amb=nn.Linear(128,2)
        self.route=nn.Sequential(nn.Linear(137 if compose else 128,64),nn.GELU(),nn.Linear(64,5))
    def features(self,x):
        mask=x.ne(0);h=F.gelu(self.conv(self.emb(x).transpose(1,2))).transpose(1,2)
        if self.seq is not None:
            h,_=self.seq(nn.utils.rnn.pack_padded_sequence(h,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False))
            h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=x.shape[1])
        z=torch.cat([h.masked_fill(~mask[:,:,None],-1e4).amax(1),(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]],1)
        a,b,c=self.op(z),self.pol(z),self.amb(z)
        route=self.route(torch.cat([z,a.softmax(1),b.softmax(1),c.softmax(1)],1) if self.compose else z)
        return route,a,b,c
    def forward(self,x):return self.features(x)[0]
def init(arm,frozen):
    torch.manual_seed(63001)
    m=prior.Router() if arm=='continue' else Factor(arm=='compose')
    if arm=='continue':m.load_state_dict(frozen.state_dict())
    return m,torch.optim.AdamW(m.parameters(),lr=.001,foreach=False),random.Random(63002)
def advance(m,o,r,arm,p,n):
    m.train();losses=[]
    for _ in range(n):
        a=sampler(r,arm,p);x,y=old.batch(a);o.zero_grad(set_to_none=True)
        if arm=='continue':loss=F.cross_entropy(m(x),y)
        else:
            route,*heads=m.features(x);loss=F.cross_entropy(route,y)
            for key,h in zip(('op','pol','amb'),heads):
                z=torch.tensor([row[key] for row in a]);mask=z.ge(0)
                if mask.any():loss=loss+.35*F.cross_entropy(h[mask],z[mask])
        require(bool(torch.isfinite(loss)),'finite loss');loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return losses
def gate(z):
    accepted=z['valid']-z['false_reject'];correct=accepted-z['wrong_accepted']
    return z['valid']>0 and z['invalid']>0 and accepted*100>=70*z['valid'] and z['false_accept']*100<=5*z['invalid'] and accepted>0 and correct*100>=95*accepted
GRID=[0.,.5,.6,.7,.8,.9,.95,.98,.99,.995,.999]
def evaluate(m,slot):
    rows=fixtures();prob=old.probabilities(m,rows)
    def panel(s):return [(r,q) for r,q in zip(rows,prob) if r['split']==s]
    def score(a,t):return old.metrics([r for r,q in a],[q for r,q in a],t)
    val=panel('validation');grid=[dict(threshold=t,**score(val,t)) for t in GRID]
    feasible=[x for x in grid if gate(x)]
    # Explicitly unqualified diagnostic threshold if no validation gate passes.
    best=max(feasible or grid,key=lambda z:(z['exact'],-z['false_accept'],-z['threshold']))
    t=best['threshold'];panels={}
    for s in sorted({x['split'] for x in rows}):
        a=panel(s);cases=[]
        for j,(r,q) in enumerate(a):
            k=old.predict(q,t);symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
            expected='?' if r['label']==4 else ''.join(symbols[i] for i in copy.indices(prior.PRIMS[r['label']],len(symbols))[:-1])
            actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],symbols)[:2]
            cases.append(dict(text=r['text'],label=r['label'],route=k,expected=expected,actual=actual,stop=stop,exact=actual==expected and stop in ('eos','router_reject')))
        panels[s]=dict(raw=score(a,0),calibrated=score(a,t),curve=[dict(threshold=u,**score(a,u)) for u in GRID],end_to_end=sum(x['exact'] for x in cases),cases=cases)
    qualified=bool(feasible) and all(gate(panels[s]['calibrated']) for s in ('lexical','template','combined')) and panels['archive61']['raw']['exact']>=41
    return dict(threshold=t,validation_feasible=bool(feasible),semantic_gate=qualified,panels=panels)
def state(m,o,r,arm,step):
    return dict(model=m.state_dict(),optimizer=o.state_dict(),rng=r.getstate(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=hashlib.sha256(canonical(fixtures())).hexdigest())
def restore(path,arm,frozen,step):
    d=torch.load(path,weights_only=True,map_location='cpu');m,o,r=init(arm,frozen)
    require(d['arm']==arm and d['step']==step and d['scope']==hashlib.sha256(canonical(fixtures())).hexdigest(),'scope')
    m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);r.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,r
def parity(m,e):
    x,_=old.batch([r for r in fixtures() if r['split']=='combined']);m.eval()
    with torch.inference_mode():
        a=torch.cat([m(z[None]) for z in x]);b=torch.cat([m(z) for z in x.split(8)])
    delta=float((a-b).abs().max());t=e['threshold']
    agrees=sum(old.predict(u,t)==old.predict(v,t) for u,v in zip(a.softmax(1).tolist(),b.softmax(1).tolist()))
    return dict(max_delta=delta,agreement=agrees,count=len(x),pass_gate=delta<=2e-5 and agrees==len(x))
def main(parent,out,mode='learn'):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU)
    limit=min([3600]+[v for v in (soft,hard) if v!=resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_CPU,(limit,limit))
    slot,frozen=old.parents(parent);root=pathlib.Path(out);p=pools()
    require(all(p),'empty class');require(all(any(x['split']==s and x['label']<4 for x in fixtures()) for s in ('validation','lexical','template','combined')),'empty panel')
    if mode=='learn':root.mkdir(parents=True,exist_ok=False)
    reports={}
    for arm in ('frozen',*ARMS):
        start=time.process_time();d=root/arm
        if mode=='learn':d.mkdir()
        m=frozen
        if arm!='frozen':
            if mode=='learn':
                m,o,r=init(arm,frozen);advance(m,o,r,arm,p,STEPS-REPLAY)
                torch.save(state(m,o,r,arm,STEPS-REPLAY),d/'recovery.pt')
                a=advance(m,o,r,arm,p,REPLAY)
                torch.save(state(m,o,r,arm,STEPS),d/'checkpoint.pt')
                z,zo,zr=restore(d/'recovery.pt',arm,frozen,STEPS-REPLAY)
                b=advance(z,zo,zr,arm,p,REPLAY)
                require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and r.getstate()==zr.getstate(),'recovery')
                (d/'recovery.pt').unlink()
                save_file({k:v.detach().clone().contiguous() for k,v in m.state_dict().items()},str(d/'weights.safetensors'))
            else:
                m,o,r=restore(d/'checkpoint.pt',arm,frozen,STEPS)
                q=random.Random(63002)
                for _ in range(STEPS):sampler(q,arm,p)
                require(q.getstate()==r.getstate(),'sampler')
                require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer count')
                require(all(int(s['step'])==STEPS and all(torch.isfinite(v).all() for v in s.values() if torch.is_tensor(v)) for s in o.state_dict()['state'].values()),'optimizer')
            require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        e=evaluate(m,slot);inf=parity(m,e)
        report=dict(evaluation=e,inference=inf,parameters=sum(v.numel() for v in m.parameters()),tensors=len(m.state_dict()),primary_updates=0 if arm=='frozen' else STEPS,replay_updates=0 if arm=='frozen' else REPLAY,positions=0 if arm=='frozen' else (STEPS+REPLAY)*8*WIDTH,training_admission=0)
        if mode=='learn':
            report['cpu_seconds']=time.process_time()-start
            report['recovery_bit_exact']=arm!='frozen'
            (d/'benchmark.json').write_text(json.dumps(report,indent=2))
        else:
            old_report=json.loads((d/'benchmark.json').read_text())
            require(e==old_report['evaluation'],'predictions')
            require(inf['pass_gate']==old_report['inference']['pass_gate'],'parity gate')
        reports[arm]=dict(semantic_gate=e['semantic_gate'],inference=inf,panels={k:v['calibrated'] for k,v in e['panels'].items()})
    if mode=='learn':(root/'fixtures.json').write_bytes(canonical(fixtures()))
    else:require((root/'fixtures.json').read_bytes()==canonical(fixtures()),'fixtures')
    print(json.dumps(reports),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
