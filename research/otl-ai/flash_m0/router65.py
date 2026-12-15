"""F65: matched byte and learned subword encoders; factorized operation semantics.
No external model, dictionary-based route selection, or conversational admission.
All new instructions are authored synthetic; historical rehearsal is train-only."""
import hashlib,json,pathlib,random,sys,time,resource,sqlite3,math
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import continue64 as c
import router64 as r
import router62 as old
import verify63_continuation as v
from model import canonical,require,equal
from ledger54 import filehash
STEPS=6000
REPLAY=20
WIDTH=64
BATCH=16
ARMS=('byte','hybrid','composition')
INITIAL='19080af928a7619c4a8b0e4429871ddb3adf9d35'
FINAL_AUDIT='7e46a880bd576d51ca71b7f16a8bc088bde5825e4b453453760222bcb54465b4'
# Each pair is an independently authored quantity or direction expression.
# Cartesian combination creates varied four-way minimal contrasts.
Q={
 'train':(('all entries','one entry'),('every item','a single item'),('the full list','only one value'),('each symbol','just one symbol'),('the entire sequence','a lone element'),('all tokens','one token only'),('the complete series','a solitary member'),('every value','one value alone'),('the whole arrangement','a single member'),('all elements','exactly one element')),
 'validation':(('the complete collection','one isolated entry'),('the entire set of items','one selected item'),('each of the values','a lone value')),
 'test':(('the totality of entries','a sole entry'),('the unabridged list','a solitary item'),('the whole succession','one constituent'))}
D={
 'train':(('from left to right','from right to left'),('starting at the front','starting at the back'),('beginning with the first','beginning with the last'),('in forward direction','in backward direction'),('from head toward tail','from tail toward head'),('starting at the beginning','starting at the ending'),('from the earliest position','from the latest position'),('in ascending index order','in descending index order'),('starting at the left edge','starting at the right edge'),('from start toward finish','from finish toward start')),
 'validation':(('starting at the leading edge','starting at the trailing edge'),('from initial toward final','from final toward initial'),('in natural progression','in inverted progression')),
 'test':(('from foremost to hindmost','from hindmost to foremost'),('from outset to conclusion','from conclusion to outset'),('from low to high index','from high to low index'))}
# Singular requests specify the exact position rather than an arbitrary
# element along a traversal. Keep paired directions semantically unambiguous.
D_SINGLE={
 'train':(('at the leftmost position','at the rightmost position'),('at the front','at the back'),('at the first position','at the last position'),('at the start of the list','at the end of the list'),('at the head','at the tail'),('at the beginning','at the ending'),('at the earliest position','at the latest position'),('at the minimum index','at the maximum index'),('on the left edge','on the right edge'),('at the start','at the finish')),
 'validation':(('at the leading edge','at the trailing edge'),('at the initial position','at the final position'),('at the natural first position','at the natural last position')),
 'test':(('at the foremost position','at the hindmost position'),('at the outset','at the conclusion'),('with the lowest index','with the highest index'))}
T={'train':('return {} {}','show {} {}','give {} {}','emit {} {}','output {} {}','read {} {}'),
   'validation':('provide {} {}','retrieve {} {}','report {} {}'),
   'test':('present {} {}','deliver {} {}','display {} {}')}
BAD={'train':('sort the values by size','remove every repeated symbol','insert a new value','calculate the mean','translate the entire list','shuffle the sequence','replace each digit','sum the numbers'),
     'validation':('calculate a checksum','count distinct values','encode the list as octal'),
     'test':('rotate each entry','merge neighboring pairs','compute the median')}
# Full instruction families add variation beyond the Cartesian grammar.
DIRECT={
 'train':(('repeat this without changing its sequence','repeat this in the opposite sequence','give me what comes at the start','give me what comes at the end'),('leave the arrangement intact','turn the arrangement around','isolate the opening member','isolate the closing member'),('produce the list as supplied','produce the list in reverse order','select the item before the rest','select the item after the rest'),('keep the order of every value','invert the order of every value','keep only the earliest value','keep only the latest value'),('return the input unchanged','return the input backwards','return the entry at index zero','return the entry at the highest index'),('copy the sequence as written','read the sequence in reverse','extract the first member alone','extract the last member alone')),
 'validation':(('echo the list in the same order','echo the list in reverse order','extract the item in the initial position','extract the item in the final position'),),
 'test':(('reproduce the arrangement without permutation','reproduce the arrangement in reverse progression','pick the item that precedes all others','pick the item that succeeds all others'),)}
def fixtures():
    history=c.fixtures()
    blocked={x['text'].casefold() for x in history+r.fixtures()+r.c.fixtures()+r.r.fixtures()+old.fixtures()+r.r.prior.router_rows()}
    seen=set(blocked);rows=[]
    def group(split,g,positive,invalid):
        texts=positive+invalid;keys=[x.casefold() for x in texts]
        if len(set(keys))!=8 or any(k in seen or not 0<len(k.encode())<=WIDTH for k in keys):return
        seen.update(keys)
        for i,t in enumerate(texts):
            op=i%4;valid=i<4
            rows.append(dict(split=split,text=t,label=op if valid else 4,kind='positive' if valid else 'negative',op=op if valid or t.startswith('avoid ') or t.startswith('do not ') else -1,pol=0 if valid else int(t.startswith(('avoid ','do not '))),amb=int(not valid and (' or ' in t or 'unspecified' in t)),group=g,pair=g+'/'+str(op)))
    for split,l,t in [('train','train','train'),('validation','validation','validation'),('lexical','test','train'),('template','train','test'),('combined','test','test')]:
        for qi,q in enumerate(Q[l]):
            for di,d in enumerate(D[l]):
                for ti,fmt in enumerate(T[t]):
                    pos=[fmt.format(q[k//2],(d if k<2 else D_SINGLE[l][di])[k%2]) for k in range(4)]
                    # Alternate matched rejection contrasts; short unsupported strings are separately sampled below.
                    neg=[('do not ' if (qi+di+ti+k)%2 else 'avoid ')+w for k,w in enumerate(pos)]
                    group(split,split+'/grid/'+str(qi)+'/'+str(di)+'/'+str(ti),pos,neg)
        # Direct paraphrases are independently split; wrapper sets differ between panels.
        wraps={'train':('{}','kindly {}','task: {}'),'validation':('your task: {}',),'test':('request: {}','please proceed: {}')}
        for j,four in enumerate(DIRECT[l]):
            for i,fmt in enumerate(wraps[t]):
                pos=[fmt.format(w) for w in four]
                group(split,split+'/direct/'+str(j)+'/'+str(i),pos,['avoid '+w for w in pos])
        # Balanced auxiliary panels contain hard conflicts and unsupported requests,
        # with matched valid instructions not used by another panel.
        for j,w in enumerate(BAD[l]):
            # Four rejection types and four explicit valid controls with an independent wrapper.
            prefix={'train':'work item ','validation':'check ','test':'case '}[t]+str(j)+': '
            fmt=T[t][j%len(T[t])]
            pos=[prefix+fmt.format(Q[l][0][k//2],(D[l][0] if k<2 else D_SINGLE[l][0])[k%2]) for k in range(4)]
            # Invalid labels reflect unsupported operations or genuinely unspecified choices.
            neg=[prefix+w,prefix+'choose an unspecified operation',prefix+'copy or reverse',prefix+'first or last']
            group(split,split+'/reject/'+str(j),pos,neg)
    for x in history:
        if x['split']!='train':rows.append(dict(x,split=x['split'] if x['split'].startswith('archive') else 'archive64expanded-'+x['split']))
    return rows
def training():
    fresh=[x for x in fixtures() if x['split']=='train'];a,b=c.training()
    legacy=list({x['text'].casefold():x for x in a+b}.values())
    held={x['text'].casefold() for x in fixtures() if x['split']!='train'}
    require(not held&{x['text'].casefold() for x in fresh+legacy},'held-out overlap')
    return fresh,legacy
def pools():
    a,b=training();groups={}
    for x in a:groups.setdefault(x['group'],[]).append(x)
    g=list(groups.values());require(len(g)>200 and all([x['label'] for x in z]==[0,1,2,3,4,4,4,4] for z in g),'balanced groups')
    return g,[[x for x in b if x['label']==i] for i in range(5)]
def sample(rng,p):
    g,b=p;a,z=rng.sample(g,2);a=list(a);z=list(z)
    # Keep the first contrast family intact. Four historical valid examples and
    # four historical invalid examples replace the second family on half the updates.
    if rng.random()<.5:z=[rng.choice(b[i]) for i in range(4)]+[rng.choice(b[4]) for _ in range(4)]
    return a+z
class Encoder(nn.Module):
    def __init__(self,hybrid=False,compose=False):
        super().__init__();self.hybrid=hybrid;self.compose=compose
        self.emb=nn.Embedding(257,48,padding_idx=0);self.pos=nn.Parameter(torch.zeros(1,WIDTH,48))
        self.conv=nn.Conv1d(48,48,5,padding=2)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(48,4,96,dropout=0.,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(96);self.sem=nn.Linear(96,48)
        self.route=nn.Linear(48,5);self.direction=nn.Linear(48,2);self.cardinality=nn.Linear(48,2)
        self.pol=nn.Linear(96,2);self.amb=nn.Linear(96,2)
        if hybrid:
            self.subword=nn.Embedding(4097,24,padding_idx=0)
            self.subproj=nn.Linear(72,48,bias=False)
    def ngrams(self,x):
        # Learned hashed UTF-8 subword n-grams (not a pretrained BPE vocabulary).
        # Padding and incomplete windows map to zero; no cross-end wraparound.
        y=F.pad(x,(0,3));h=x;valid=x.ne(0);out=[]
        for j in range(1,4):
            z=y[:,j:j+x.shape[1]];h=(h*257+z)%4096;valid=valid&z.ne(0)
            out.append(self.subword((h+1)*valid.long()))
        return self.subproj(torch.cat(out,dim=-1))
    def features(self,x):
        mask=x.ne(0);h=self.emb(x)
        if self.hybrid:h=h+self.ngrams(x)
        h=h+F.gelu(self.conv(h.transpose(1,2))).transpose(1,2)+self.pos[:,:x.shape[1]]
        h=self.encoder(h,src_key_padding_mask=~mask)
        z=self.norm(torch.cat([h.masked_fill(~mask[:,:,None],-1e4).amax(1),(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]],1))
        sem=self.sem(z);route=self.route(sem);di=self.direction(sem);ca=self.cardinality(sem)
        if self.compose:
            factor=(ca[:,:,None]+di[:,None,:]).reshape(-1,4)
            route=torch.cat([route[:,:4]+factor,route[:,4:]],1)
        return route,di,ca,self.pol(z),self.amb(z),F.normalize(sem,dim=1)
    def forward(self,x):return self.features(x)[0]
def init(arm):
    require(arm in ARMS,'arm');torch.manual_seed(65001)
    m=Encoder(arm!='byte',arm=='composition')
    return m,torch.optim.AdamW(m.parameters(),lr=.001,foreach=False),random.Random(65002)
def loss_for(m,rows,arm):
    x,y=old.batch(rows);route,di,ca,pol,amb,sem=m.features(x);valid=y.lt(4)
    loss=F.cross_entropy(route,y)+.5*c.margin(route[valid,:4],y[valid])
    loss=loss+.5*(F.cross_entropy(di[valid],y[valid]%2)+F.cross_entropy(ca[valid],y[valid]//2))
    for key,logits in [('pol',pol),('amb',amb)]:
        target=torch.tensor([z[key] for z in rows]);mask=target.ge(0)
        if mask.any():loss=loss+.35*F.cross_entropy(logits[mask],target[mask])
    if arm=='composition':loss=loss+.25*r.contrastive(sem[valid],y[valid])
    return loss
def advance(m,o,rng,arm,p,n):
    m.train();losses=[]
    for _ in range(n):
        rows=sample(rng,p);o.zero_grad(set_to_none=True);loss=loss_for(m,rows,arm)
        require(bool(torch.isfinite(loss)),'finite loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return losses
def scope():
    return hashlib.sha256(canonical(dict(fixtures=fixtures(),training=training(),initial=INITIAL,audit=FINAL_AUDIT,steps=STEPS,replay=REPLAY,batch=BATCH))).hexdigest()
def save(path,m,o,rng,arm,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=scope()),path)
def restore(path,arm,step):
    d=torch.load(path,weights_only=True,map_location='cpu');require(d['arm']==arm and d['step']==step and d['scope']==scope(),'scope')
    m,o,rng=init(arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);rng.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,rng
def evaluate(m,slot):
    rows=fixtures()
    with r.c.replacement('fixtures',lambda:rows):
        e=r.r.evaluate(m,slot);return e,r.r.parity(m,e)
def authenticate(audit,initial):
    require(filehash(audit)==FINAL_AUDIT,'F64 closure pin')
    a=json.loads(pathlib.Path(audit).read_text())
    require(a['primary_updates']==18000 and a['replay_updates']==120 and a['positions']==18554880 and a['promotion']=='blocked' and a['optimizer_updates']==a['training_admission']==0,'F64 closure')
    require(all(not z['qualification']['qualified'] for z in a['reports'].values()),'parent disposition')
    h=v.verify_manifest(pathlib.Path(initial))
    require(len(h)==13 and h['attention/checkpoint.pt']=='eb861bead31eb002b14b8dfbb774ba36d64a300c08ffdfc48de168b64adce7f1','frozen parent pin')
def ledger_open(path):
    db=sqlite3.connect(path);db.execute('CREATE TABLE work(arm TEXT PRIMARY KEY,primary_updates INTEGER,replay_updates INTEGER,positions INTEGER,cpu REAL,status TEXT)');db.commit();return db
def reserve(db,arm):
    require(arm in ARMS and STEPS<=6000,'arm cap')
    with db:
        db.execute('BEGIN IMMEDIATE')
        require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved')
        n,p,c=db.execute('SELECT COALESCE(SUM(primary_updates),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0) FROM work').fetchone()
        pos=(STEPS+REPLAY)*BATCH*WIDTH
        require(n+STEPS<=24000 and p+pos<=49152000 and c+1200<=43200,'cap')
        db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',(arm,STEPS,REPLAY,pos,1200,'reserved'))
def finish(db,arm,cpu):
    require(math.isfinite(cpu) and 0<=cpu<=1200,'arm CPU')
    with db:require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE arm=? AND status='reserved'",(cpu,arm)).rowcount==1,'reservation')
def main(parent,initial,audit,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);cap=min([3600]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    authenticate(audit,initial);slot,_=old.parents(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    p=pools();rows=fixtures();(out/'fixtures.json').write_bytes(canonical(rows))
    db=ledger_open(out/'ledger.sqlite')
    m,_,_=r.restore(pathlib.Path(initial)/'attention/checkpoint.pt','attention',4000)
    require(equal(load_file(str(pathlib.Path(initial)/'attention/weights.safetensors')),m.state_dict()),'frozen binary')
    start=time.process_time();base,inf=evaluate(m,slot);cpu=time.process_time()-start
    (out/'frozen.json').write_text(json.dumps(dict(evaluation=base,inference=inf,cpu_seconds=cpu,primary_updates=0,replay_updates=0,positions=0,training_admission=0),indent=2))
    with db:db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',('frozen',0,0,0,cpu,'complete'))
    for arm in ARMS:
        reserve(db,arm);start=time.process_time();d=out/arm;d.mkdir();m,o,rng=init(arm)
        advance(m,o,rng,arm,p,STEPS-REPLAY);save(d/'recovery.pt',m,o,rng,arm,STEPS-REPLAY)
        a=advance(m,o,rng,arm,p,REPLAY);save(d/'checkpoint.pt',m,o,rng,arm,STEPS)
        z,zo,zr=restore(d/'recovery.pt',arm,STEPS-REPLAY);b=advance(z,zo,zr,arm,p,REPLAY)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and rng.getstate()==zr.getstate(),'recovery')
        (d/'recovery.pt').unlink();save_file({k:t.detach().clone().contiguous() for k,t in m.state_dict().items()},str(d/'weights.safetensors'))
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        e,inf=evaluate(m,slot);cpu=time.process_time()-start
        report=dict(arm=arm,scope=scope(),parameters=sum(t.numel() for t in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,positions=(STEPS+REPLAY)*BATCH*WIDTH,cpu_seconds=cpu,recovery_bit_exact=True,evaluation=e,inference=inf,qualification=v.qualification(e,inf,base),training_admission=0)
        (d/'benchmark.json').write_text(json.dumps(report,indent=2));finish(db,arm,cpu)
        print('F65',arm,json.dumps(dict(qualification=report['qualification'],inference=inf,panels={k:z['calibrated'] for k,z in e['panels'].items()})),flush=True)
    db.row_factory=sqlite3.Row;ledger=[dict(x) for x in db.execute('SELECT * FROM work ORDER BY arm')];db.close()
    require(len(ledger)==4 and all(x['status']=='complete' for x in ledger),'ledger')
    (out/'ledger.json').write_text(json.dumps(ledger,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
