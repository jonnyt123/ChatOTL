"""Foundation66: contextual direction concept supervision and historical retention.
Same small byte architecture, initialization, batch size and sample order for all
trainable arms. Auxiliary concept examples count toward the position budget.
Synthetic authored sources only; real conversational admission remains zero."""
import hashlib,json,pathlib,random,sys,time,resource,sqlite3,math
from functools import lru_cache
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import router65 as r
import eval66 as ev
import concept66 as concepts
from model import canonical,require,equal
from ledger54 import filehash
import verify63_continuation as v
STEPS=6000
REPLAY=20
WIDTH=64
ROUTE_BATCH=16
CONCEPT_BATCH=8
BATCH=24
ARMS=('control','direction','retention')
INITIAL='8b0a6d281d2b2d08248edf16aa0a72087f15ff74'
FINAL_AUDIT='74d8d71ac7ae07f6239c8ae6d2ed4d5821fe1999d79773699a9fab8f5014c51f'
PRIMARY_CAP=24000
POSITION_CAP=49152000
CPU_CAP=43200
def fixtures():
    history=r.fixtures();a,b=r.training()
    blocked={x['text'].casefold() for x in history+a+b}
    # Explicitly reserve all prior research fixtures, including unused old rows.
    for f in (r.c.fixtures,r.r.fixtures,r.r.c.fixtures,r.r.r.fixtures,r.old.fixtures,r.r.r.prior.router_rows):
        blocked.update(x['text'].casefold() for x in f())
    seen=set(blocked);rows=[]
    def group(split,g,positive,invalid):
        texts=positive+invalid;keys=[x.casefold() for x in texts]
        if len(set(keys))!=8 or any(k in seen or not 0<len(k.encode())<=WIDTH for k in keys):return
        seen.update(keys)
        for i,t in enumerate(texts):
            valid=i<4;op=i%4;neg=t.startswith(('avoid ','do not '))
            rows.append(dict(split=split,text=t,label=op if valid else 4,kind='positive' if valid else 'negative',op=op if valid or neg else -1,pol=int(not valid and neg),amb=int(not valid and (' or ' in t or 'unspecified' in t)),group=g,pair=g+'/'+str(op),source='authored66'))
    def direct(split,families,wrappers):
        for i,g in enumerate(families):
            for j,w in enumerate(wrappers):
                pos=[w.format(x) for x in g]
                group(split,split+'/direct/'+str(i)+'/'+str(j),pos,[('avoid ' if (i+j+k)%2 else 'do not ')+x for k,x in enumerate(pos)])
    def grid(split,wrappers):
        for qi,q in enumerate(concepts.QUANTITY):
            for di,d in enumerate(concepts.TRAVERSE):
                for j,w in enumerate(wrappers):
                    for ti,t in enumerate(concepts.GRAMMAR):
                        pos=[w.format(t.format(q[k//2],(d if k<2 else concepts.POSITION[di])[k%2])) for k in range(4)]
                        group(split,split+'/grid/'+str(qi)+'/'+str(di)+'/'+str(j)+'/'+str(ti),pos,[('avoid ' if (qi+di+j+k)%2 else 'do not ')+x for k,x in enumerate(pos)])
    # Fresh lexical and combined families authored separately in eval66.py.
    direct('train',concepts.DIRECT,ev.TRAIN_WRAPS)
    grid('train',('{}','please {}','now {}'))
    direct('validation',ev.VALIDATION,ev.VAL_WRAPS)
    direct('lexical',ev.LEXICAL,ev.TRAIN_WRAPS)
    direct('template',concepts.DIRECT,ev.TEST_WRAPS)
    grid('template',ev.TEST_WRAPS[:1])
    direct('combined',ev.LEXICAL,ev.TEST_WRAPS)
    # Preserve the diverse rejection training already present in previous train data.
    for x in history:
        if x['split']!='train':rows.append(dict(x,split=x['split'] if x['split'].startswith('archive') else 'archive65-'+x['split']))
    return rows
def concept_rows():
    # Never add conceptual phrases as routing examples or infer their labels by rules.
    held={x['text'].casefold() for x in fixtures() if x['split']!='train'}
    train={x['text'].casefold() for x in fixtures() if x['split']=='train'}
    a,b=r.training();train.update(x['text'].casefold() for x in a+b)
    seen=held|train;groups=[]
    for i,pair in enumerate(concepts.CONCEPTS):
        for j,w in enumerate(('{}','note: {}','the rule is: {}','in this case, {}')):
            texts=[w.format(s) for s in pair];keys=[s.casefold() for s in texts]
            if len(set(keys))!=2 or any(s in seen or not 0<len(s.encode())<=WIDTH for s in keys):continue
            seen.update(keys)
            groups.append([dict(text=s,label=k,group='concept/'+str(i)+'/'+str(j),source='authored66_concept') for k,s in enumerate(texts)])
    require(len(groups)>=60,'concept diversity')
    return groups
def training():
    rows=fixtures();fresh=[x for x in rows if x['split']=='train'];a,b=r.training()
    legacy=list({x['text'].casefold():dict(x,source='historical_train') for x in a+b}.values())
    held={x['text'].casefold() for x in rows if x['split']!='train'}
    require(not held&{x['text'].casefold() for x in fresh+legacy},'heldout overlap')
    return fresh,legacy
def pools():
    a,b=training();groups={}
    for x in a:groups.setdefault(x['group'],[]).append(x)
    g=list(groups.values());require(len(g)>200 and all([x['label'] for x in z]==[0,1,2,3,4,4,4,4] for z in g),'complete groups')
    return g,[[x for x in b if x['label']==i] for i in range(5)],concept_rows()
def sample(rng,p):
    g,b,c=p;a,z=rng.sample(g,2);a=list(a);z=list(z)
    if rng.random()<.75:z=[rng.choice(b[i]) for i in range(4)]+[rng.choice(b[4]) for _ in range(4)]
    aux=[x for pair in rng.sample(c,CONCEPT_BATCH//2) for x in pair]
    return a+z,aux
def init(arm):
    require(arm in ARMS,'arm');torch.manual_seed(66001)
    m=r.Encoder(False,False)
    return m,torch.optim.AdamW(m.parameters(),lr=.001,foreach=False),random.Random(66002)
def weighted(loss,w):
    return (loss*w).sum()/w.sum()
def loss_for(m,rows,aux,arm):
    require(len(rows)==ROUTE_BATCH and len(aux)==CONCEPT_BATCH,'batch')
    x,y=r.old.batch(rows+aux);route,di,ca,pol,amb,sem=m.features(x)
    y=y[:ROUTE_BATCH];valid=y.lt(4)
    w=torch.tensor([2. if arm=='retention' and z.get('source')=='historical_train' else 1. for z in rows])
    route=route[:ROUTE_BATCH]
    loss=weighted(F.cross_entropy(route,y,reduction='none'),w)+.5*r.c.margin(route[valid,:4],y[valid])
    d=di[:ROUTE_BATCH][valid];c=ca[:ROUTE_BATCH][valid];dv=y[valid]%2;cv=y[valid]//2
    dy=torch.tensor([z['label'] for z in aux]);aux_di=di[ROUTE_BATCH:]
    loss=loss+.5*weighted(F.cross_entropy(c,cv,reduction='none'),w[valid])
    direction_weight=.5 if arm=='control' else 1.
    loss=loss+direction_weight*(weighted(F.cross_entropy(d,dv,reduction='none'),w[valid])+F.cross_entropy(aux_di,dy))
    for key,logits in [('pol',pol),('amb',amb)]:
        target=torch.tensor([z[key] for z in rows]);mask=target.ge(0)
        if mask.any():loss=loss+.35*weighted(F.cross_entropy(logits[:ROUTE_BATCH][mask],target[mask],reduction='none'),w[mask])
    if arm!='control':
        # Align directional concepts across route examples and declarative snippets,
        # while separately training cardinality. No keyword inference at runtime.
        emb=F.normalize(torch.cat([sem[:ROUTE_BATCH][valid,:24],sem[ROUTE_BATCH:,:24]],0),dim=1)
        loss=loss+.3*r.r.contrastive(emb,torch.cat([dv,dy]))
        # Explicit opposing concept pairs must be correctly separated.
        loss=loss+.25*r.c.margin(aux_di,dy)
    return loss
def advance(m,o,rng,arm,p,n):
    m.train();losses=[]
    for _ in range(n):
        rows,aux=sample(rng,p);o.zero_grad(set_to_none=True);loss=loss_for(m,rows,aux,arm)
        require(bool(torch.isfinite(loss)),'finite loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return losses
def scope():
    return hashlib.sha256(canonical(dict(fixtures=fixtures(),training=training(),concepts=concept_rows(),parent=INITIAL,audit=FINAL_AUDIT,steps=STEPS,replay=REPLAY,batch=BATCH,objective='direction-margin-contrast-retention-v1',seed=66002))).hexdigest()
def save(path,m,o,rng,arm,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=scope()),path)
def restore(path,arm,step):
    d=torch.load(path,weights_only=True,map_location='cpu');require(d['arm']==arm and d['step']==step and d['scope']==scope(),'scope')
    m,o,rng=init(arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);rng.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,rng
def authenticate(audit,initial):
    require(filehash(audit)==FINAL_AUDIT,'F65 final audit pin');a=json.loads(pathlib.Path(audit).read_text())
    require(a['primary_updates']==18000 and a['replay_updates']==60 and a['positions']==18493440 and a['verified_hashes']==14 and a['optimizer_updates']==a['training_admission']==0 and a['promotion']=='blocked','F65 closed scope')
    require(all(not z['qualification']['qualified'] for z in a['reports'].values()),'parent disposition')
    h=v.verify_manifest(pathlib.Path(initial))
    require(len(h)==14 and h['byte/checkpoint.pt']=='f984c82bac05b46eaee142e4f3e374991f7a205776afcf7bbcd57d189c66cc6a','frozen parent pin')
    return a
def evaluate(m,slot):
    rows=fixtures()
    with r.r.c.replacement('fixtures',lambda:rows):
        e=r.r.r.evaluate(m,slot);return e,r.r.r.parity(m,e)
def qualification(e,inf,base,audit):
    q=v.qualification(e,inf,base)
    # Also retain the stronger measured historical F64 attention reference from
    # the independently audited F65 run, not only the F65 byte control.
    archived=audit['frozen']['evaluation']['panels'];checks={}
    for k,z in archived.items():
        if k=='train':continue
        name=k if k.startswith('archive') else 'archive65-'+k
        require(name in e['panels'],'historical reference coverage')
        checks[name]=dict(minimum=z['raw']['exact'],actual=e['panels'][name]['raw']['exact'])
    q['historical_reference_nonregression']=all(z['actual']>=z['minimum'] for z in checks.values())
    q['historical_reference']=checks
    q['qualified']=bool(q['qualified'] and q['historical_reference_nonregression'])
    return q
def ledger_open(path):
    db=sqlite3.connect(path);db.execute('CREATE TABLE work(arm TEXT PRIMARY KEY,primary_updates INTEGER,replay_updates INTEGER,positions INTEGER,cpu REAL,status TEXT)');db.commit();return db
def reserve(db,arm):
    require(arm in ARMS and STEPS<=6000,'arm cap')
    with db:
        db.execute('BEGIN IMMEDIATE')
        require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved')
        n,p,c=db.execute('SELECT COALESCE(SUM(primary_updates),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0) FROM work').fetchone()
        pos=(STEPS+REPLAY)*BATCH*WIDTH
        require(n+STEPS<=PRIMARY_CAP and p+pos<=POSITION_CAP and c+1200<=CPU_CAP,'cap')
        db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',(arm,STEPS,REPLAY,pos,1200,'reserved'))
def finish(db,arm,cpu):
    require(math.isfinite(cpu) and 0<=cpu<=1200,'arm CPU')
    with db:require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE arm=? AND status='reserved'",(cpu,arm)).rowcount==1,'reservation')
def main(parent,initial,audit,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);cap=min([3600]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    verified=authenticate(audit,initial);slot,_=r.old.parents(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    p=pools();rows=fixtures();(out/'fixtures.json').write_bytes(canonical(rows));(out/'concepts.json').write_bytes(canonical(concept_rows()))
    db=ledger_open(out/'ledger.sqlite')
    m,_,_=r.restore(pathlib.Path(initial)/'byte/checkpoint.pt','byte',6000)
    require(equal(load_file(str(pathlib.Path(initial)/'byte/weights.safetensors')),m.state_dict()),'frozen binary')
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
        require(all(int(s['step'])==STEPS for s in o.state_dict()['state'].values()),'optimizer')
        e,inf=evaluate(m,slot);cpu=time.process_time()-start
        report=dict(arm=arm,scope=scope(),parameters=sum(t.numel() for t in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,positions=(STEPS+REPLAY)*BATCH*WIDTH,route_positions=(STEPS+REPLAY)*ROUTE_BATCH*WIDTH,concept_positions=(STEPS+REPLAY)*CONCEPT_BATCH*WIDTH,cpu_seconds=cpu,recovery_bit_exact=True,evaluation=e,inference=inf,qualification=qualification(e,inf,base,verified),training_admission=0)
        (d/'benchmark.json').write_text(json.dumps(report,indent=2));finish(db,arm,cpu)
        print('F66',arm,json.dumps(dict(qualification=report['qualification'],inference=inf,panels={k:z['calibrated'] for k,z in e['panels'].items()})),flush=True)
    db.row_factory=sqlite3.Row;ledger=[dict(x) for x in db.execute('SELECT * FROM work ORDER BY arm')];db.close()
    require(len(ledger)==4 and all(x['status']=='complete' for x in ledger),'ledger')
    (out/'ledger.json').write_text(json.dumps(ledger,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
