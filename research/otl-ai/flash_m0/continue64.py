"""F64 continuation: audited optimizer parents, new paired operator curriculum.
All examples authored synthetic or previous training-only fixtures."""
import json,pathlib,sys,random,hashlib,sqlite3,math,time,resource
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import router64 as r
from model import canonical,require,equal
from ledger54 import filehash
from verify63_continuation import verify_manifest
PIN='19080af928a7619c4a8b0e4429871ddb3adf9d35'
AUDIT='b13f085f96a19e60966c7013009fd9969cde296001fdc48cb0de7a4000292d44'
MORE=2000
REPLAY=20
# Matched minimal contrast families: replace only direction or cardinality cues.
PAIRS={
'train':(('send all entries from left to right','send all entries from right to left','send one entry from the left','send one entry from the right'),('list everything starting at the front','list everything starting at the back','list only the front entry','list only the back entry'),('output every symbol beginning at the start','output every symbol beginning at the end','output one symbol at the start','output one symbol at the end'),('return all items from beginning to end','return all items from end to beginning','return just the beginning item','return just the ending item'),('write the values in forward order','write the values in backward order','write the first value alone','write the last value alone'),('give the full sequence left to right','give the full sequence right to left','give a single leftmost value','give a single rightmost value'),('read all tokens from head to tail','read all tokens from tail to head','read just the head token','read just the tail token'),('return the sequence as it stands','return the sequence in mirror order','return the entry at the start alone','return the entry at the end alone'),('show every element in original order','show every element in inverse order','show only the earliest element','show only the latest element'),('deliver all entries starting with the first','deliver all entries starting with the last','deliver only the first entry','deliver only the last entry'),('give all symbols in ascending position','give all symbols in descending position','give the symbol at minimum position','give the symbol at maximum position'),('output each item in its existing order','output each item in inverted order','output the initial item by itself','output the terminal item by itself')),
'validation':(('read the whole series forwards','read the whole series backwards','read only the leading value','read only the trailing value'),('return all elements in input sequence','return all elements in opposite sequence','return just the opening value','return just the closing value')),
'test':(('report the entire string in supplied order','report the entire string in inverse order','report the sole entry at the outset','report the sole entry at the conclusion'),('render the sequence without displacement','render the sequence in flipped direction','render the element preceding all others','render the element succeeding all others'),('give the complete arrangement as received','give the complete arrangement reversed','give the item at the foremost position','give the item at the rearmost position'))}
T={'train':('{}','as requested, {}','for this sequence, {}','your task is to {}','instruction: {}','with this input, {}','can you {}','I would prefer you to {}'), 'validation':('for the data provided, {}','the operation requested: {}'), 'test':('in this instance, {}','using these symbols, {}','the desired result: {}')}
BAD={'train':('sort by character code','discard alternating entries','double each number','compute a hash','insert a new entry','convert to uppercase','count distinct values','randomly sample an entry'),'validation':('compute a standard deviation','remove adjacent repeats'),'test':('rotate the sequence by two','find repeated characters','convert to octal')}
def fixtures():
    history=r.fixtures()
    blocked={x['text'].casefold() for x in history+r.c.fixtures()+r.r.fixtures()+r.old.fixtures()+r.r.prior.router_rows()}
    seen=set(blocked);rows=[]
    def add(s,text,y,kind,op,pol,amb,pair,group,template):
        key=text.casefold()
        if key in seen or len(key.encode())>r.WIDTH:return
        seen.add(key);rows.append(dict(split=s,text=text,label=y,kind=kind,op=op,pol=pol,amb=amb,pair=pair,group=group,template=template))
    for s,l,t in [('train','train','train'),('validation','validation','validation'),('lexical','test','train'),('template','train','test'),('combined','test','test')]:
        for n,group in enumerate(PAIRS[l]):
            for i,fmt in enumerate(T[t]):
                g=s+'/'+str(n)+'/'+str(i)
                for op,w in enumerate(group):
                    pair=g+'/'+str(op)
                    add(s,fmt.format(w),op,'positive',op,0,0,pair,g,fmt)
                    for neg in ('do not '+w,'avoid '+w):add(s,fmt.format(neg),4,'negative',op,1,0,pair,g,fmt)
                    add(s,fmt.format(w+' or '+('copy','reverse','first','last')[(op+1)%4]),4,'conflict',-1,0,1,pair,g,fmt)
        for w in BAD[l]:
            for i,fmt in enumerate(T[t]):add(s,fmt.format(w),4,'unsupported',4,0,0,s+w+str(i),s+w,fmt)
        for w in ('select an action without specifying it','choose whichever operation','perform an unspecified transformation'):
            for i,fmt in enumerate(T[t]):add(s,fmt.format(w),4,'ambiguity',4,0,1,s+w+str(i),s+w,fmt)
    for x in history:
        if x['split']!='train':rows.append(dict(x,split=x['split'] if x['split'].startswith('archive') else 'archive64-'+x['split']))
    return rows
def training():
    fresh=[x for x in fixtures() if x['split']=='train'];a,b=r.training()
    legacy=a+b
    held={x['text'].casefold() for x in fixtures() if x['split']!='train'}
    require(not held&{x['text'].casefold() for x in fresh+legacy},'heldout leakage')
    return fresh,legacy
def pools():
    a,b=training();groups={}
    for x in a:
        if x['label']<4:groups.setdefault(x['group'],{})[x['label']]=x
    complete=[list(g[i] for i in range(4)) for g in groups.values() if len(g)==4]
    require(len(complete)>20,'complete operator groups')
    return dict(groups=complete,fresh=[[x for x in a if x['label']==i] for i in range(5)],legacy=[[x for x in b if x['label']==i] for i in range(5)])
def sample(rng,p):
    a,b=rng.sample(p['groups'],2);a=list(a);b=list(b)
    # Same 16 samples for all three arms; half of updates contain previous training-only rehearsal.
    neg=p['fresh'][4]
    def negatives(v):
        out=[]
        for row in v:
            q=[x for x in neg if x['pair']==row['pair']]
            out.append(rng.choice(q or neg))
        return out
    na,nb=negatives(a),negatives(b)
    for k,kind in [(2,'unsupported'),(3,'ambiguity')]:nb[k]=rng.choice([x for x in neg if x['kind']==kind])
    if rng.random()<.5:
        k=rng.randrange(4);b[k]=rng.choice(p['legacy'][k]);nb[k]=rng.choice(p['legacy'][4])
    return a+na+b+nb
def margin(logits,target):
    # Force the correct operation above the strongest competing valid operator.
    correct=logits.gather(1,target[:,None]).squeeze(1)
    others=logits.masked_fill(F.one_hot(target,logits.shape[1]).bool(),-1e4).amax(1)
    return F.relu(1.+others-correct).mean()
def advance(m,o,rng,arm,p,n):
    m.train();losses=[]
    for _ in range(n):
        rows=sample(rng,p);x,y=r.old.batch(rows);o.zero_grad(set_to_none=True)
        route,*heads=m.features(x);valid=y.lt(4)
        loss=F.cross_entropy(route,y)+.5*margin(route[valid,:4],y[valid])
        for key,h in zip(('op','pol','amb'),heads[:3]):
            z=torch.tensor([row[key] for row in rows]);mask=z.ge(0)
            if mask.any():loss=loss+(.7 if key=='op' else .35)*F.cross_entropy(h[mask],z[mask])
        if arm=='contrastive':
            # Align only affirmative paraphrases, not negated or ambiguous requests.
            loss=loss+.35*r.contrastive(heads[3][valid],y[valid])
        require(bool(torch.isfinite(loss)),'finite loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return losses
def scope():
    return hashlib.sha256(canonical(dict(fixtures=fixtures(),training=training(),parent=PIN,audit=AUDIT,more=MORE,replay=REPLAY))).hexdigest()
def authenticate(audit,previous):
    require(filehash(audit)==AUDIT,'initial audit pin');a=json.loads(pathlib.Path(audit).read_text())
    require(a['primary_updates']==12000 and a['replay_updates']==60 and a['positions']==12349440 and a['verified_hashes']==13 and a['optimizer_updates']==a['training_admission']==0 and a['promotion']=='blocked','initial scope')
    require(all(not z['qualification']['qualified'] and z['inference']['pass_gate'] for z in a['reports'].values()),'audit disposition')
    h=verify_manifest(pathlib.Path(previous));require(len(h)==13,'parent hashes')
    pins={'cnn':'f96370651bc544b7af6b98b68450b353aeb4d41914c9fe295afbc693ff5b69a0','attention':'eb861bead31eb002b14b8dfbb774ba36d64a300c08ffdfc48de168b64adce7f1','contrastive':'9061b4e37ad175d82e0aa19016f1741ea30a30fa4d86e9852ebbae7c4efec50c'}
    require(all(h[k+'/checkpoint.pt']==v for k,v in pins.items()),'checkpoint pins')
    return a
class Ledger:
    def __init__(self,path):self.path=path
    def seed(self,previous,audit):
        a=authenticate(audit,previous);previous=pathlib.Path(previous)
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE work(id TEXT PRIMARY KEY,arm TEXT,primary_updates INTEGER,replay_updates INTEGER,positions INTEGER,cpu REAL,status TEXT)')
            for arm in r.ARMS:
                b=json.loads((previous/arm/'benchmark.json').read_text())
                require(b['primary_updates']==4000 and b['replay_updates']==20 and b['positions']==4116480,'prior arm')
                db.execute('INSERT INTO work VALUES(?,?,?,?,?,?,?)',('prior-'+arm,arm,4000,20,4116480,b['cpu_seconds'],'complete'))
            cpu=json.loads((previous/'frozen.json').read_text())['cpu_seconds']
            db.execute('INSERT INTO work VALUES(?,?,?,?,?,?,?)',('prior-frozen','frozen',0,0,0,cpu,'complete'))
            require(math.isclose(db.execute('SELECT SUM(cpu) FROM work').fetchone()[0],a['recorded_cpu_seconds'],abs_tol=1e-9),'prior cpu')
    def reserve(self,arm):
        require(arm in r.ARMS,'arm')
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved reservation')
            n,p,c=db.execute('SELECT SUM(primary_updates),SUM(positions),SUM(cpu) FROM work').fetchone()
            u=db.execute('SELECT SUM(primary_updates) FROM work WHERE arm=?',(arm,)).fetchone()[0]
            positions=(MORE+REPLAY)*r.BATCH*r.WIDTH
            require(u+MORE<=6000 and n+MORE<=24000 and p+positions<=49152000 and c+1200<=43200,'cap')
            db.execute('INSERT INTO work VALUES(?,?,?,?,?,?,?)',('continuation-'+arm,arm,MORE,REPLAY,positions,1200,'reserved'))
    def finish(self,arm,cpu):
        require(math.isfinite(cpu) and 0<=cpu<=1200,'cpu')
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE id=? AND status='reserved'",(cpu,'continuation-'+arm)).rowcount==1,'reservation')
    def report(self):
        with sqlite3.connect(self.path) as db:
            db.row_factory=sqlite3.Row;return [dict(x) for x in db.execute('SELECT * FROM work ORDER BY id')]
def save(path,m,o,rng,arm,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=scope()),path)
def restore(path,arm,step):
    d=torch.load(path,weights_only=True,map_location='cpu');require(d['arm']==arm and d['step']==step and d['scope']==scope(),'scope')
    m,o,rng=r.init(arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);rng.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,rng
def evaluate(m,slot):
    rows=fixtures()
    with r.c.replacement('fixtures',lambda:rows):
        e=r.r.evaluate(m,slot);return e,r.r.parity(m,e)
def main(parent,previous,audit,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);cap=min([3600]+[v for v in (soft,hard) if v!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    authenticate(audit,previous);slot,_=r.old.parents(parent);previous=pathlib.Path(previous);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    ledger=Ledger(out/'ledger.sqlite');ledger.seed(previous,audit);p=pools();(out/'fixtures.json').write_bytes(canonical(fixtures()))
    for arm in r.ARMS:
        ledger.reserve(arm);start=time.process_time();d=out/arm;d.mkdir()
        m,o,rng=r.restore(previous/arm/'checkpoint.pt',arm,r.STEPS)
        require(equal(load_file(str(previous/arm/'weights.safetensors')),m.state_dict()),'parent weights')
        advance(m,o,rng,arm,p,MORE-REPLAY);save(d/'recovery.pt',m,o,rng,arm,r.STEPS+MORE-REPLAY)
        a=advance(m,o,rng,arm,p,REPLAY);save(d/'checkpoint.pt',m,o,rng,arm,r.STEPS+MORE)
        z,zo,zr=restore(d/'recovery.pt',arm,r.STEPS+MORE-REPLAY);b=advance(z,zo,zr,arm,p,REPLAY)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and rng.getstate()==zr.getstate(),'recovery')
        (d/'recovery.pt').unlink();save_file({k:v.detach().clone().contiguous() for k,v in m.state_dict().items()},str(d/'weights.safetensors'))
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(all(int(s['step'])==r.STEPS+MORE for s in o.state_dict()['state'].values()),'optimizer')
        e,inf=evaluate(m,slot);cpu=time.process_time()-start
        report=dict(arm=arm,scope=scope(),primary_updates=MORE,replay_updates=REPLAY,cumulative_primary=r.STEPS+MORE,positions=(MORE+REPLAY)*r.BATCH*r.WIDTH,cpu_seconds=cpu,recovery_bit_exact=True,evaluation=e,inference=inf,training_admission=0)
        (d/'benchmark.json').write_text(json.dumps(report,indent=2));ledger.finish(arm,cpu)
        print('F64_CONTINUATION',arm,json.dumps(dict(gate=e['semantic_gate'],inference=inf,panels={k:v['calibrated'] for k,v in e['panels'].items()})),flush=True)
    (out/'ledger.json').write_text(json.dumps(ledger.report(),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
