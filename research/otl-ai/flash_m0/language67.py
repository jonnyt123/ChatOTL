"""F67 shared language representations, NOT a generative or general-purpose LLM.
Three matched successors of the internal F65 byte encoder. Human-written NLI,
human-labeled adversarial paraphrases, masked word-byte reconstruction, and
training-only historical rehearsal. Only research; real dialogue admission zero.
"""
import hashlib,json,pathlib,random,re,sys,time,math,resource,sqlite3
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import corpus67 as data
import router65 as r65
import router64 as r64
import router66 as r66
import challenge66 as challenge
from model import canonical,require,equal
from ledger54 import filehash
import verify63_continuation as verify
STEPS=3800
REPLAY=20
WIDTH=128
ROUTE_WIDTH=64
ARMS=('semantic','lexical','retention')
MASK=257
NATURAL_BATCH=10
ROUTE_BATCH=8
# Two clean sentences per pair, one masked copy of each sentence, one route
# batch and two frozen teacher route batches. All processed positions charged.
POSITIONS=2*NATURAL_BATCH*WIDTH+3*ROUTE_BATCH*ROUTE_WIDTH
CAP=49152000
F65='8b0a6d281d2b2d08248edf16aa0a72087f15ff74'
F64='19080af928a7619c4a8b0e4429871ddb3adf9d35'
F66='d027cc572a4df605cbdff8bdd57e5cf0199964d4'
def encode(text):
    b=text.encode('utf-8');require(0<len(b)<=WIDTH,'natural sentence bounds')
    return [x+1 for x in b]+[0]*(WIDTH-len(b))
def mask_words(text,rng):
    b=text.encode('utf-8');x=encode(text);y=[-100]*WIDTH
    spans=[(m.start(),m.end()) for m in re.finditer(rb'\S+',b)]
    require(bool(spans),'no lexical spans')
    rng.shuffle(spans);goal=max(1,math.ceil(.15*len(b)));count=0
    for a,z in spans:
        for i in range(a,z):y[i]=x[i]-1;x[i]=MASK
        count+=z-a
        if count>=goal:break
    return x,y
class Language(nn.Module):
    def __init__(self,parent):
        super().__init__()
        self.shared=r65.Encoder(False,False)
        self.shared.emb=nn.Embedding(258,48,padding_idx=0)
        self.shared.pos=nn.Parameter(torch.zeros(1,WIDTH,48))
        # Copy every internal tensor. Extend only vocabulary and positional rows.
        state=self.shared.state_dict();old=parent.state_dict()
        require(set(state)==set(old),'parent tensors')
        with torch.no_grad():
            for k,v in old.items():
                if k=='emb.weight':state[k][:257].copy_(v)
                elif k=='pos':state[k][:,:64].copy_(v)
                else:state[k].copy_(v)
        self.shared.load_state_dict(state)
        self.nli=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,3))
        self.paraphrase=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,2))
        self.mask_bias=nn.Parameter(torch.zeros(256))
    def forward(self,x):return self.shared(x)
    def hidden(self,x):
        m=x.ne(0);require(bool(m.any(1).all()),'empty sentence')
        h=self.shared.emb(x)
        h=h+F.gelu(self.shared.conv(h.transpose(1,2))).transpose(1,2)+self.shared.pos[:,:x.shape[1]]
        h=self.shared.encoder(h,src_key_padding_mask=~m)
        z=self.shared.norm(torch.cat([h.masked_fill(~m[:,:,None],-1e4).amax(1),(h*m[:,:,None]).sum(1)/m.sum(1)[:,None]],1))
        return h,F.normalize(self.shared.sem(z),dim=1)
    def pairs(self,x,task):
        _,z=self.hidden(x);u,w=z[::2],z[1::2]
        if task=='snli':logits=self.nli(torch.cat([u,w,(u-w).abs(),u*w],1))
        else:
            require(task=='paws','task')
            logits=self.paraphrase(torch.cat([(u-w).abs(),u*w],1))
        return logits,(u*w).sum(1)
    def masked(self,x,target):
        h,_=self.hidden(x)
        keep=target.ne(-100);require(bool(keep.any()),'mask target')
        return F.linear(h[keep],self.shared.emb.weight[1:257],self.mask_bias),target[keep]
def init(parent):
    torch.manual_seed(67001);m=Language(parent)
    return m,torch.optim.AdamW(m.parameters(),lr=.0005,foreach=False),random.Random(67002)
def pools(rows):
    p={}
    for s,n in [('snli',3),('paws',2)]:
        p[s]=[[z for z in rows[s+'/train'] if z['label']==k] for k in range(n)]
        require(all(p[s]),'empty natural class')
    a,b=r66.training()
    legacy=list({data.sentkey(x['text']):x for x in a+b}.values())
    held={data.sentkey(x['text']) for x in r66.fixtures() if x['split']!='train'}|{data.sentkey(x['text']) for x in challenge.fixtures()}
    natural_held={data.sentkey(z[k]) for name,items in rows.items() if not name.endswith('/train') for z in items for k in ('a','b')}
    require(not (held|natural_held)&{data.sentkey(x['text']) for x in legacy},'historical or natural-heldout rehearsal leakage')
    p['route']=[[z for z in legacy if z['label']==k] for k in range(5)]
    require(all(p['route']),'empty route class')
    return p
def sample(rng,p):
    n=[rng.choice(a) for a in p['snli']]
    s=[rng.choice(a) for a in p['paws']]
    route=[rng.choice(p['route'][k]) for k in range(4)]+[rng.choice(p['route'][4]) for _ in range(4)]
    masked=[mask_words(z[k],rng) for z in n+s for k in ('a','b')]
    return n,s,route,masked
def clean(rows):
    return torch.tensor([encode(z[k]) for z in rows for k in ('a','b')]),torch.tensor([z['label'] for z in rows])
def route_loss(m,x,y,rows):
    route,di,ca,pol,amb,_=m.shared.features(x);valid=y.lt(4)
    loss=F.cross_entropy(route,y)+.5*(F.cross_entropy(di[valid],y[valid]%2)+F.cross_entropy(ca[valid],y[valid]//2))
    for k,logits in [('pol',pol),('amb',amb)]:
        targets=torch.tensor([z[k] for z in rows]);keep=targets.ge(0)
        if keep.any():loss=loss+.35*F.cross_entropy(logits[keep],targets[keep])
    return loss,route
def loss_for(m,teachers,batch,arm):
    n,s,rows,masked=batch
    nx,ny=clean(n);sx,sy=clean(s)
    nl,nc=m.pairs(nx,'snli');pl,pc=m.pairs(sx,'paws')
    mx=torch.tensor([a for a,b in masked]);my=torch.tensor([b for a,b in masked])
    ml,mt=m.masked(mx,my)
    rx,ry=r65.old.batch(rows);rl,route=route_loss(m,rx,ry,rows)
    # Cosine scores supplement learned pair-classification; contradiction is
    # not automatically a synonym for semantic unrelatedness.
    similarity=F.mse_loss(pc,(sy.float()*2-1)*.5)
    with torch.no_grad():t1,t2=(t(rx) for t in teachers)
    kd=sum(F.kl_div(F.log_softmax(route/2,1),F.softmax(t/2,1),reduction='batchmean')*4 for t in (t1,t2))/2
    mw=.1 if arm=='semantic' else .6
    kw=.5 if arm=='retention' else 0.
    loss=F.cross_entropy(nl,ny)+F.cross_entropy(pl,sy)+.2*similarity+mw*F.cross_entropy(ml,mt)+.75*rl+kw*kd
    return loss
def advance(m,o,rng,teachers,arm,p,n):
    losses=[];m.train()
    for _ in range(n):
        batch=sample(rng,p);o.zero_grad(set_to_none=True);loss=loss_for(m,teachers,batch,arm)
        require(bool(torch.isfinite(loss)),'finite loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return losses
def scope(manifest_sha,history_sha,audit_sha):
    return hashlib.sha256(canonical(dict(schema='F67-shared-language-v1',manifest=manifest_sha,history=history_sha,audit=audit_sha,parent=F65,teacher=F64,steps=STEPS,replay=REPLAY,positions=POSITIONS,seed=67002))).hexdigest()
def save(path,m,o,rng,arm,step,scope):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=scope),path)
def restore(path,parent,arm,step,scope):
    d=torch.load(path,map_location='cpu',weights_only=True);require((d['arm'],d['step'],d['scope'])==(arm,step,scope),'checkpoint scope')
    m,o,rng=init(parent);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);rng.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,rng
def authenticate(audit,audit_sha,local,retained,f65,f64):
    require(filehash(audit)==audit_sha,'F66 independent audit pin')
    a=json.loads(pathlib.Path(audit).read_text())
    require(a['primary_updates']==18000 and a['replay_updates']==60 and a['positions']==27740160 and a['verified_hashes']==15 and a['optimizer_updates']==a['training_admission']==0 and a['promotion']=='blocked','F66 closed scope')
    require(all(not z['qualification']['qualified'] for z in a['reports'].values()),'F66 disposition')
    require((pathlib.Path(local)/'manifest.json').read_bytes()==pathlib.Path(retained).read_bytes(),'corpus manifest mismatch')
    manifest=json.loads(pathlib.Path(retained).read_bytes());rows=json.loads((pathlib.Path(local)/'local-pairs.json').read_bytes())
    require(manifest['schema']=='F67-corpus-v1' and manifest['training_admission']==manifest['optimizer_updates']==0,'source scope')
    require(set(rows)==set(manifest['panels']),'panel identities')
    for k,rs in rows.items():
        require([data.row_manifest(z) for z in rs]==manifest['panels'][k],'source row identity')
        source,split=k.split('/')
        require(all(z['source']==source and z['split']==split for z in rs),'split identity')
        require(len(rs)==len(data.LABELS[source])*data.CAP[split],'balanced size')
    h65=verify.verify_manifest(pathlib.Path(f65));h64=verify.verify_manifest(pathlib.Path(f64))
    require(len(h65)==14 and h65['byte/checkpoint.pt']=='f984c82bac05b46eaee142e4f3e374991f7a205776afcf7bbcd57d189c66cc6a','F65 parent pin')
    require(len(h64)==13 and h64['attention/checkpoint.pt']=='eb861bead31eb002b14b8dfbb774ba36d64a300c08ffdfc48de168b64adce7f1','F64 teacher pin')
    return rows
@torch.inference_mode()
def evaluate_language(m,rows):
    m.eval();results={}
    for source,n in [('snli',3),('paws',2)]:
        for split in ('validation','test'):
            key=source+'/'+split;rs=rows[key];conf=[[0]*n for _ in range(n)];scores=[[] for _ in range(n)];pred=[]
            mask_rng=random.Random(67100);correct=targets=0;nll=0.
            for i in range(0,len(rs),16):
                a=rs[i:i+16];x,y=clean(a);logits,cos=m.pairs(x,source)
                for j,k,v,row in zip(y.tolist(),logits.argmax(1).tolist(),cos.tolist(),a):
                    conf[j][k]+=1;scores[j].append(v);pred.append(dict(index=row['index'],label=j,prediction=k))
                masks=[mask_words(z[k],mask_rng) for z in a for k in ('a','b')]
                ml,mt=m.masked(torch.tensor([a for a,b in masks]),torch.tensor([b for a,b in masks]))
                correct+=int(ml.argmax(1).eq(mt).sum());targets+=len(mt);nll+=float(F.cross_entropy(ml,mt,reduction='sum'))
            results[key]=dict(count=len(rs),exact=sum(conf[i][i] for i in range(n)),confusion=conf,cosine_by_label=[sum(z)/len(z) for z in scores],balanced_chance=1/n,masked_targets=targets,masked_exact=correct,masked_nll=nll/targets,predictions=pred)
    return results
@torch.inference_mode()
def natural_parity(m,rows):
    m.eval();result={}
    for source in ('snli','paws'):
        selected=rows[source+'/test'][:32];x,_=clean(selected)
        a,ac=m.pairs(x,source);parts=[m.pairs(z,source) for z in x.split(2)]
        b=torch.cat([z[0] for z in parts]);bc=torch.cat([z[1] for z in parts])
        delta=max(float((a-b).abs().max()),float((ac-bc).abs().max()))
        agree=int(a.argmax(1).eq(b.argmax(1)).sum())
        result[source]=dict(max_delta=delta,agreement=agree,count=len(selected),pass_gate=delta<=2e-5 and agree==len(selected))
    return result
def ledger_open(path):
    db=sqlite3.connect(path);db.execute('CREATE TABLE work(arm TEXT PRIMARY KEY,primary_updates INTEGER,replay_updates INTEGER,positions INTEGER,cpu REAL,status TEXT)');db.commit();return db
def reserve(db,arm):
    require(arm in ARMS and STEPS<=6000,'arm cap')
    with db:
        db.execute('BEGIN IMMEDIATE')
        require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved')
        n,p,c=db.execute('SELECT COALESCE(SUM(primary_updates),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0) FROM work').fetchone()
        pos=(STEPS+REPLAY)*POSITIONS
        require(n+STEPS<=24000 and p+pos<=CAP and c+1200<=43200,'budget')
        db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',(arm,STEPS,REPLAY,pos,1200,'reserved'))
def main(parent,f65,f64,audit,audit_sha,local,retained,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);limit=min([3600]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_CPU,(limit,limit))
    rows=authenticate(audit,audit_sha,local,retained,f65,f64);p=pools(rows)
    f65=pathlib.Path(f65);f64=pathlib.Path(f64);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    parent65,_,_=r65.restore(f65/'byte/checkpoint.pt','byte',6000);parent64,_,_=r64.restore(f64/'attention/checkpoint.pt','attention',4000)
    for m,path in ((parent65,f65/'byte/weights.safetensors'),(parent64,f64/'attention/weights.safetensors')):
        require(equal(load_file(str(path)),m.state_dict()),'teacher binary');m.eval();m.requires_grad_(False)
    teachers=(parent65,parent64)
    slot,_=r65.old.parents(parent)
    db=ledger_open(out/'ledger.sqlite')
    start=time.process_time();base,base_inf=r66.evaluate(parent65,slot);base64,base64_inf=r66.evaluate(parent64,slot)
    # Frozen reference is a route retention control; no learned natural-pair
    # head is claimed for it.
    frozen_cpu=time.process_time()-start
    (out/'frozen.json').write_text(json.dumps(dict(f65=base,f64=base64,f65_inference=base_inf,f64_inference=base64_inf,cpu_seconds=frozen_cpu,training_admission=0),indent=2))
    with db:db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',('frozen',0,0,0,frozen_cpu,'complete'))
    sh=scope(filehash(retained),hashlib.sha256(canonical(r66.training())).hexdigest(),audit_sha)
    for arm in ARMS:
        reserve(db,arm);start=time.process_time();d=out/arm;d.mkdir();m,o,rng=init(parent65)
        advance(m,o,rng,teachers,arm,p,STEPS-REPLAY);save(d/'recovery.pt',m,o,rng,arm,STEPS-REPLAY,sh)
        a=advance(m,o,rng,teachers,arm,p,REPLAY);save(d/'checkpoint.pt',m,o,rng,arm,STEPS,sh)
        z,zo,zr=restore(d/'recovery.pt',parent65,arm,STEPS-REPLAY,sh);b=advance(z,zo,zr,teachers,arm,p,REPLAY)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and rng.getstate()==zr.getstate(),'recovery')
        (d/'recovery.pt').unlink();save_file({k:t.detach().clone().contiguous() for k,t in m.state_dict().items()},str(d/'weights.safetensors'))
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(all(int(st['step'])==STEPS for st in o.state_dict()['state'].values()),'optimizer steps')
        language=evaluate_language(m,rows);language_inf=natural_parity(m,rows);e,inf=r66.evaluate(m,slot)
        q=verify.qualification(e,inf,base);q64=verify.qualification(e,inf,base64);stress=challenge.evaluate(m,slot,e['threshold'])
        cpu=time.process_time()-start;require(math.isfinite(cpu) and cpu<=1200,'arm CPU')
        report=dict(arm=arm,scope=sh,parameters=sum(t.numel() for t in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,positions=(STEPS+REPLAY)*POSITIONS,cpu_seconds=cpu,recovery_bit_exact=True,language=language,language_inference=language_inf,routing=e,inference=inf,qualification_f65=q,qualification_f64=q64,challenge=stress,training_admission=0,promotion=False)
        (d/'benchmark.json').write_text(json.dumps(report,indent=2))
        with db:require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE arm=? AND status='reserved'",(cpu,arm)).rowcount==1,'reservation')
        print('F67',arm,json.dumps(dict(language={k:{x:y for x,y in v.items() if x!='predictions'} for k,v in language.items()},routing_qualified=q['qualified'] and q64['qualified'] and stress['passed'])),flush=True)
    db.row_factory=sqlite3.Row;ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')];db.close()
    require(len(ledger)==4 and all(z['status']=='complete' for z in ledger) and sum(z['cpu'] for z in ledger)<=43200,'ledger')
    (out/'ledger.json').write_text(json.dumps(ledger,indent=2))
    (out/'scope.json').write_text(json.dumps(dict(scope=sh,corpus_manifest_sha256=filehash(retained),audit_sha256=audit_sha,positions_per_update=POSITIONS,primary_updates=3*STEPS,replay_updates=3*REPLAY,positions=3*(STEPS+REPLAY)*POSITIONS,training_admission=0,promotion=False),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
