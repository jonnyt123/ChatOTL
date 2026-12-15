"""F68 matched token-interaction research; not a generative LLM.
Three trained arms: same architecture, self- vs cross-sentence attention and
random vs inherited initialization. No new training on historical checkpoints.
"""
import hashlib,json,pathlib,random,re,sys,time,math,resource,sqlite3
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import language67 as l
import corpus68 as data
import verify63_continuation as v
from model import canonical,require,equal
from ledger54 import filehash
ARMS=('random_cross','inherited_self','inherited_cross')
STEPS=2000
REPLAY=20
WIDTH=128
# 16 sentences, each clean, contextual interaction, masked; route + 2 teachers.
POSITIONS=3*16*128+3*8*64
CAP=49152000
F67_AUDIT='3ca8ce1ebfba189be26722d3bd954d8d69f72e4dbfa4807e11ca280e46cd42df'
F67_SCOPE='d9e608826d5ea6b9f09a62c8d39f797490e9a532e3cce85c18199cc2e3c86992'
F67_CHECKPOINT='11fbdb9628e8decddb0d003006b5365834f13a1723fbb54c9c034727541935d5'
F68_CORPUS='079dc4aeeba2bb99f54b52a7644da19abe843cc853460af07158d0259e124809'
class Contextual(l.Language):
    def __init__(self,base,inherited,cross):
        # Same seeded new layers and parameter counts in all three arms.
        torch.manual_seed(68001)
        super().__init__(base)
        if inherited:self.load_state_dict(inherited.state_dict())
        self.cross=cross
        self.q=nn.Linear(48,48,bias=False);self.k=nn.Linear(48,48,bias=False)
        self.fuse=nn.Linear(192,48)
    def pairs(self,x,task):
        h,_=self.hidden(x);mask=x.ne(0)
        require(x.shape[0]%2==0,'paired sentences')
        index=torch.arange(x.shape[0],device=x.device)
        other=index.bitwise_xor(1) if self.cross else index
        target=h[other];target_mask=mask[other]
        att=(self.q(h)@self.k(target).transpose(1,2))/math.sqrt(48.)
        aligned=att.masked_fill(~target_mask[:,None,:],-1e4).softmax(-1)@target
        f=h+F.gelu(self.fuse(torch.cat([h,aligned,h-aligned,h*aligned],-1)))
        z=self.shared.norm(torch.cat([f.masked_fill(~mask[:,:,None],-1e4).amax(1),(f*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]],1))
        z=F.normalize(self.shared.sem(z),dim=1);a,b=z[::2],z[1::2]
        if task=='snli':logits=self.nli(torch.cat([a,b,(a-b).abs(),a*b],1))
        else:
            require(task=='paws','pair task');logits=self.paraphrase(torch.cat([(a-b).abs(),a*b],1))
        return logits,(a*b).sum(1)
def init(parent,arm):
    require(arm in ARMS,'arm')
    base,_,_=l.r65.init('byte')
    m=Contextual(base,parent if arm!='random_cross' else None,arm!='inherited_self')
    return m,torch.optim.AdamW(m.parameters(),lr=.0005,foreach=False)
def pools(rows):
    p={}
    for source,n in [('snli',3),('mnli',3),('paws',2)]:
        p[source]=[]
        for k in range(n):
            z=[a for a in rows[source+'/train'] if a['label']==k]
            require(bool(z),'empty class')
            random.Random(68002+len(p[source])+100*len(p)).shuffle(z)
            p[source].append(z)
    # Historical routing data already passed F67 quarantine. Also exclude new
    # natural heldouts; never sample HANS or MNLI dev for learning.
    p['route']=l.pools(rows)['route']
    return p
def sample(p,step):
    rng=random.Random(68003+step)
    # One source/class example per update, no replacement until a class is exhausted.
    n=[a[step%len(a)] for source in ('snli','mnli') for a in p[source]]
    s=[a[step%len(a)] for a in p['paws']]
    route=[rng.choice(p['route'][i]) for i in range(4)]+[rng.choice(p['route'][4]) for _ in range(4)]
    masked=[l.mask_words(z[k],rng) for z in n+s for k in ('a','b')]
    return n,s,route,masked
def loss_for(m,teachers,batch):
    n,s,rows,masked=batch
    nx,ny=l.clean(n);sx,sy=l.clean(s)
    nl,_=m.pairs(nx,'snli');pl,pc=m.pairs(sx,'paws')
    ml,mt=m.masked(torch.tensor([a for a,b in masked]),torch.tensor([b for a,b in masked]))
    rx,ry=l.r65.old.batch(rows);rl,route=l.route_loss(m,rx,ry,rows)
    with torch.no_grad():t1,t2=(t(rx) for t in teachers)
    kd=sum(F.kl_div(F.log_softmax(route/2,1),F.softmax(t/2,1),reduction='batchmean')*4 for t in (t1,t2))/2
    return F.cross_entropy(nl,ny)+F.cross_entropy(pl,sy)+.2*F.mse_loss(pc,(sy.float()*2-1)*.5)+.4*F.cross_entropy(ml,mt)+.75*rl+.5*kd
def advance(m,o,teachers,p,start,end):
    m.train();losses=[]
    for step in range(start,end):
        o.zero_grad(set_to_none=True);loss=loss_for(m,teachers,sample(p,step))
        require(bool(torch.isfinite(loss)),'finite loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(loss.detach()))
    return losses
def save(path,m,o,arm,step,scope):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=scope,sampler='step-indexed-v1'),path)
def restore(path,parent,arm,step,scope):
    d=torch.load(path,map_location='cpu',weights_only=True)
    require((d['arm'],d['step'],d['scope'],d['sampler'])==(arm,step,scope,'step-indexed-v1'),'checkpoint scope')
    m,o=init(parent,arm);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);torch.set_rng_state(d['torch_rng']);return m,o
def authenticate(f65,f64,a67,learn67,old_local,old_pin,new_local,new_pin,a66):
    require(filehash(a67)==F67_AUDIT,'F67 closure pin')
    audit=json.loads(pathlib.Path(a67).read_text())
    require((audit['verified_hashes'],audit['primary_updates'],audit['replay_updates'],audit['positions'],audit['optimizer_updates'],audit['training_admission'],audit['promotion'])==(14,11400,60,46940160,0,0,'blocked'),'F67 closure')
    require(all(not z['qualification_f65']['qualified'] and not z['qualification_f64']['qualified'] for z in audit['reports'].values()),'F67 dispositions')
    h=v.verify_manifest(pathlib.Path(learn67));require(len(h)==14 and h['retention/checkpoint.pt']==F67_CHECKPOINT,'F67 parent pin')
    old=l.authenticate(a66,'7ccb0ecaa8d44d4a2eaf83b6ea8f697302b8c42381dcfcb2435eeb1454dc34d7',old_local,old_pin,f65,f64)
    raw=pathlib.Path(new_pin).read_bytes();require(filehash(new_pin)==F68_CORPUS and raw==(pathlib.Path(new_local)/'manifest.json').read_bytes(),'F68 corpus pin')
    manifest=json.loads(raw);new=json.loads((pathlib.Path(new_local)/'local-pairs.json').read_bytes())
    require(manifest['schema']=='F68-corpus-v1' and manifest['parent_sha256']==data.F67_SHA and manifest['optimizer_updates']==manifest['training_admission']==0,'F68 source scope')
    require(set(new)=={'mnli/train','mnli/validation_matched','mnli/validation_mismatched','hans/test'} and set(new)==set(manifest['panels']),'panels')
    for name,z in new.items():
        require([dict(data.c.row_manifest(q),genre=q.get('genre','')) for q in z]==manifest['panels'][name],'row identity')
        source,split=name.split('/')
        require(all(q['source']==source and q['split']==split for q in z),'split identity')
        if source=='mnli':
            require(len(z)==3*len(data.GENRES[split])*data.CAP[split] and all(q['genre'] in data.GENRES[split] for q in z),'genre scope')
        else:require(len(z)==600,'HANS count')
    used={k for panel in old.values() for row in panel for k in data.c.keys(row)}
    for panel in new.values():
        current={k for row in panel for k in data.c.keys(row)}
        require(not current&used,'cross-corpus sentence isolation');used.update(current)
    f65=pathlib.Path(f65);f64=pathlib.Path(f64);learn67=pathlib.Path(learn67)
    p65,_,_=l.r65.restore(f65/'byte/checkpoint.pt','byte',6000);p64,_,_=l.r64.restore(f64/'attention/checkpoint.pt','attention',4000)
    p67,_,_=l.restore(learn67/'retention/checkpoint.pt',p65,'retention',3800,F67_SCOPE)
    for m,path in ((p65,f65/'byte/weights.safetensors'),(p64,f64/'attention/weights.safetensors'),(p67,learn67/'retention/weights.safetensors')):
        require(equal(load_file(str(path)),m.state_dict()),'parent binary');m.eval();m.requires_grad_(False)
    return dict(old,**new),p67,(p65,p64)
def scope(pin):
    return hashlib.sha256(canonical(dict(schema='F68-contextual-v1',manifest=filehash(pin),parent=F67_CHECKPOINT,audit=F67_AUDIT,steps=STEPS,replay=REPLAY,positions=POSITIONS,history=hashlib.sha256(canonical(l.r66.training())).hexdigest()))).hexdigest()
def overlap(z):
    words=lambda x:set(re.findall(r'\w+',x.casefold()))
    a,b=words(z['a']),words(z['b'])
    return 'high' if b and len(a&b)/len(b)>=.8 else 'low'
@torch.inference_mode()
def additional(m,rows):
    m.eval();out={}
    for key in ('mnli/validation_matched','mnli/validation_mismatched','hans/test'):
        rs=rows[key];n=2 if key.startswith('hans') else 3;matrix=[[0]*n for _ in range(n)];pred=[];groups={}
        for i in range(0,len(rs),16):
            batch=rs[i:i+16];x,y=l.clean(batch);logits,_=m.pairs(x,'snli');p=logits.argmax(1)
            if n==2:p=p.ne(0).long()
            for z,j,k in zip(batch,y.tolist(),p.tolist()):
                matrix[j][k]+=1;pred.append(dict(index=z['index'],label=j,prediction=k))
                name=(z.get('genre','') or 'hans')+'/'+overlap(z)+'/'+str(j)
                g=groups.setdefault(name,dict(count=0,exact=0));g['count']+=1;g['exact']+=int(j==k)
        out[key]=dict(count=len(rs),exact=sum(matrix[i][i] for i in range(n)),confusion=matrix,groups=groups,predictions=pred)
    return out
@torch.inference_mode()
def extra_parity(m,rows):
    m.eval();out={}
    for key in ('mnli/validation_matched','mnli/validation_mismatched','hans/test'):
        rs=rows[key][:32];x,_=l.clean(rs)
        a,ac=m.pairs(x,'snli');parts=[m.pairs(z,'snli') for z in x.split(2)]
        b=torch.cat([z[0] for z in parts]);bc=torch.cat([z[1] for z in parts])
        delta=max(float((a-b).abs().max()),float((ac-bc).abs().max()))
        agree=int(a.argmax(1).eq(b.argmax(1)).sum())
        out[key]=dict(max_delta=delta,agreement=agree,count=len(rs),pass_gate=delta<=2e-5 and agree==len(rs))
    return out
def natural_retention(result,base):
    return {k:dict(before=z['exact'],after=result['language'][k]['exact'],nonregression=result['language'][k]['exact']>=z['exact']) for k,z in base['language'].items()}
def evaluate(m,rows,slot):
    natural=l.evaluate_language(m,rows);extra=additional(m,rows);parity=l.natural_parity(m,rows);e,inf=l.r66.evaluate(m,slot)
    return dict(language=natural,additional=extra,language_inference=parity,additional_inference=extra_parity(m,rows),routing=e,inference=inf,challenge=l.challenge.evaluate(m,slot,e['threshold']))
def reserve(db,arm):
    require(arm in ARMS and STEPS<=6000,'arm')
    with db:
        db.execute('BEGIN IMMEDIATE')
        require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved')
        n,p,c=db.execute('SELECT COALESCE(SUM(primary_updates),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0) FROM work').fetchone()
        pos=(STEPS+REPLAY)*POSITIONS
        require(n+STEPS<=24000 and p+pos<=CAP and c+1200<=43200,'cap')
        db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',(arm,STEPS,REPLAY,pos,1200,'reserved'))
def main(parent,f65,f64,a67,learn67,old_local,old_pin,new_local,new_pin,a66,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);lim=min([3600]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_CPU,(lim,lim))
    rows,p67,teachers=authenticate(f65,f64,a67,learn67,old_local,old_pin,new_local,new_pin,a66);p=pools(rows);sh=scope(new_pin)
    slot,_=l.r65.old.parents(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);db=l.ledger_open(out/'ledger.sqlite')
    start=time.process_time();base=evaluate(p67,rows,slot);e65,i65=l.r66.evaluate(teachers[0],slot);e64,i64=l.r66.evaluate(teachers[1],slot)
    cpu=time.process_time()-start
    (out/'frozen.json').write_text(json.dumps(dict(base=base,f65=e65,f64=e64,f65_inference=i65,f64_inference=i64,cpu_seconds=cpu),indent=2))
    with db:db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',('frozen',0,0,0,cpu,'complete'))
    for arm in ARMS:
        reserve(db,arm);start=time.process_time();d=out/arm;d.mkdir();m,o=init(p67,arm)
        advance(m,o,teachers,p,0,STEPS-REPLAY);save(d/'recovery.pt',m,o,arm,STEPS-REPLAY,sh)
        a=advance(m,o,teachers,p,STEPS-REPLAY,STEPS);save(d/'checkpoint.pt',m,o,arm,STEPS,sh)
        z,zo=restore(d/'recovery.pt',p67,arm,STEPS-REPLAY,sh);b=advance(z,zo,teachers,p,STEPS-REPLAY,STEPS)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()),'recovery')
        (d/'recovery.pt').unlink();save_file({k:t.detach().clone().contiguous() for k,t in m.state_dict().items()},str(d/'weights.safetensors'))
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(len(o.state_dict()['state'])==len(list(m.parameters())) and all(int(st['step'])==STEPS for st in o.state_dict()['state'].values()),'optimizer')
        result=evaluate(m,rows,slot);q65=v.qualification(result['routing'],result['inference'],e65);q64=v.qualification(result['routing'],result['inference'],e64);q67=v.qualification(result['routing'],result['inference'],base['routing'])
        cpu=time.process_time()-start;require(math.isfinite(cpu) and cpu<=1200,'CPU')
        report=dict(arm=arm,scope=sh,parameters=sum(t.numel() for t in m.parameters()),primary_updates=STEPS,replay_updates=REPLAY,positions=(STEPS+REPLAY)*POSITIONS,cpu_seconds=cpu,recovery_bit_exact=True,**result,qualification_f65=q65,qualification_f64=q64,qualification_f67=q67,natural_retention=natural_retention(result,base),training_admission=0,promotion=False)
        (d/'benchmark.json').write_text(json.dumps(report,indent=2))
        with db:require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE arm=? AND status='reserved'",(cpu,arm)).rowcount==1,'reservation')
        print('F68',arm,json.dumps(dict(natural={k:z['exact'] for k,z in result['language'].items()},additional={k:z['exact'] for k,z in result['additional'].items()},qualified=q65['qualified'] and q64['qualified'] and q67['qualified'] and result['challenge']['passed'])),flush=True)
    db.row_factory=sqlite3.Row;ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')];db.close()
    require(len(ledger)==4 and all(z['status']=='complete' for z in ledger),'ledger')
    (out/'ledger.json').write_text(json.dumps(ledger,indent=2))
    (out/'scope.json').write_text(json.dumps(dict(scope=sh,manifest_sha256=filehash(new_pin),primary_updates=3*STEPS,replay_updates=3*REPLAY,positions=3*(STEPS+REPLAY)*POSITIONS,training_admission=0,promotion=False),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
