"""F63 continuation: same three trained arms, pinned parent optimizer and audit.
Synthetic phrase families only; no real-source admission or promotion."""
import hashlib,json,pathlib,random,sys,time,resource,contextlib
import torch
from safetensors.torch import save_file,load_file
import router63 as r
import router62 as old
from model import canonical,require,equal
from ledger54 import filehash
from ledger63 import Ledger63,PIN
AUDIT_PIN='cb338ad5998a52d0275e3e5bc41877f73999d85cdc19d66373f389f43d50d7a0'
MORE=4000
REPLAY=20
LEX={
'train':(('keep original order','copy as given','repeat unchanged','retain original sequence','leave in order','return every item','reproduce in order','keep all entries','echo the input','return as supplied','preserve the arrangement','repeat the sequence'),('reverse the list','read in opposite order','flip the sequence','invert the arrangement','start at the back','return last to first','reorder from the end','turn the order around','reverse all entries','read in descending position','output in reverse','flip all positions'),('extract first entry','return the starting element','pick initial element','choose the front item','take the earliest entry','return position one','extract the opening value','select the initial element','keep only the first','take the item at the front','choose starting entry','return the head item'),('extract final entry','return the ending element','pick terminal element','choose the rear item','take the latest entry','return the final position','extract the closing value','select the terminal element','keep only the last','take the item at the back','choose ending entry','return the tail item')),
'validation':(('echo in original sequence','return without reordering'),('read from tail to head','invert the list order'),('extract the front element','choose the opening entry'),('extract the rear element','choose the closing entry')),
'test':(('reiterate in given order','maintain the arrangement','return the unaltered list'),('traverse in opposite direction','list from final to initial','invert the sequence direction'),('take the leftmost entry','return the leading element','choose the earliest position'),('take the rightmost entry','return the trailing element','choose the terminal position'))}
T={
'train':('kindly {}','for this list, {}','with these entries, {}','I would like you to {}','the requested operation is {}','given this sequence, {}','your instruction is to {}','now {}'),
'validation':('for the supplied values, {}','the action I need is {}'),
'test':('using the input below, {}','my request today is {}','on the provided list, {}')}
BAD={'train':('sort alphabetically','add all entries','compute a checksum','convert to lowercase','remove duplicates','shuffle randomly','translate the entries','count the characters'),'validation':('calculate the mean','encode as hex'),'test':('find the median','replace vowels','compress the sequence')}
def fixtures():
    history=r.fixtures()
    blocked={x['text'].casefold() for x in history}|{x['text'].casefold() for x in old.fixtures()}|{x['text'].casefold() for x in r.prior.router_rows()}
    seen=set(blocked);out=[]
    def add(split,text,label,kind,op,pol,amb,pair):
        key=text.casefold()
        if key in seen or len(key.encode())>64:return
        seen.add(key);out.append(dict(split=split,text=text,label=label,kind=kind,op=op,pol=pol,amb=amb,pair=pair))
    for s,l,t in [('train','train','train'),('validation','validation','validation'),('lexical','test','train'),('template','train','test'),('combined','test','test')]:
        for op,words in enumerate(LEX[l]):
            for w in words:
                for i,fmt in enumerate(T[t]):
                    pair=s+'/'+w+'/'+str(i)
                    add(s,fmt.format(w),op,'positive',op,0,0,pair)
                    for neg in ('do not '+w,'avoid '+w):
                        add(s,fmt.format(neg),4,'negation',op,1,0,pair)
                    # Explicit undecided choice, not sequential composition.
                    other=LEX[l][(op+1)%4][0]
                    add(s,fmt.format('either '+w+' or '+other),4,'conflict',-1,0,1,pair)
        for w in BAD[l]:
            for i,fmt in enumerate(T[t]):add(s,fmt.format(w),4,'unsupported',4,0,0,s+'/bad/'+w+str(i))
        for w in ('choose an unspecified action','do whatever seems best','perform an unknown operation'):
            for i,fmt in enumerate(T[t]):add(s,fmt.format(w),4,'ambiguity',4,0,1,s+'/amb/'+w+str(i))
    for x in history:
        if x['split']!='train':
            out.append(dict(x,split=x['split'] if x['split'].startswith('archive') else 'archive63-'+x['split']))
    return out
def training():
    a=[x for x in fixtures() if x['split']=='train']
    held={x['text'].casefold() for x in fixtures() if x['split']!='train'}
    legacy=[x for x in r.fixtures() if x['split']=='train']
    require(not held&{x['text'].casefold() for x in a+legacy},'heldout overlap')
    return a,legacy
def pools():
    a,b=training()
    return dict(fresh=[[x for x in a if x['label']==i] for i in range(5)],legacy=[[x for x in b if x['label']==i] for i in range(5)])
def sampler(rng,arm,p):
    source=p['fresh'];a=[rng.choice(source[i]) for i in range(4)]
    neg=source[4];b=[]
    for x in a:
        matched=[q for q in neg if q['pair']==x['pair']]
        b.append(rng.choice(matched or neg))
    # Rotate negative categories while keeping two explicit minimal contrasts.
    for i,kind in [(2,'unsupported'),(3,'ambiguity')]:
        b[i]=rng.choice([q for q in neg if q['kind']==kind])
    # Balanced training-only rehearsal in all arms; never draw archived cases.
    if rng.random()<.25:
        k=rng.randrange(4);a[k]=rng.choice(p['legacy'][k]);b[k]=rng.choice(p['legacy'][4])
    return a+b
def scope():
    return hashlib.sha256(canonical(dict(fixtures=fixtures(),training=training(),parent=PIN,audit=AUDIT_PIN,more=MORE,replay=REPLAY))).hexdigest()
def authenticate(audit,root):
    require(filehash(audit)==AUDIT_PIN,'audit pin')
    a=json.loads(pathlib.Path(audit).read_text())
    require(a['all_predictions_reproduced'] and a['raw_last_delimiter_pipeline_reexecuted'] and a['verified_hashes']==12 and a['optimizer_updates']==0 and a['training_admission']==0,'audit evidence')
    require(a['actual_updates']==6060 and a['actual_positions']==3102720 and all(x['inference']['pass_gate'] for x in a['reports'].values()),'audit scope')
    root=pathlib.Path(root);hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./');q=pathlib.Path(n)
        require(not q.is_absolute() and '..' not in q.parts and n not in hashes,'manifest')
        require(filehash(root/q)==h,'parent hash');hashes[n]=h
    require(len(hashes)==12 and set(hashes)=={str(q.relative_to(root)) for q in root.rglob('*') if q.is_file()}-{'SHA256SUMS'},'manifest coverage')
    # Bind manifest entries for executable model/optimizer parents independently.
    pins={'continue':'f3e0812cd6e9aa4e7e689ff036eead72541372512c05af7f0ac6ed36ce40281b','factor':'69f0ab9727f3af9ebaac5e63288d444e354faaf654f4fb9582d3c0efa2be9a4c','compose':'a719424537e8249d98cb8d84c4f9682781cc37db4284b80de0fd466fa34ce66d'}
    require(all(hashes[k+'/checkpoint.pt']==v for k,v in pins.items()),'checkpoint pins')
    return dict(snapshot=PIN,audit_passed=True,primary_updates=6000,replay_updates=60,positions=3102720,cpu_seconds=a['recorded_learning_cpu_seconds'])
@contextlib.contextmanager
def replacement(name,value):
    before=getattr(r,name);setattr(r,name,value)
    try:yield
    finally:setattr(r,name,before)
def advance(m,o,rng,arm,p,n):
    with replacement('sampler',sampler):return r.advance(m,o,rng,arm,p,n)
def evaluate(m,slot):
    rows=fixtures()
    with replacement('fixtures',lambda:rows):
        e=r.evaluate(m,slot);inf=r.parity(m,e)
    return e,inf
def save(path,m,o,rng,arm,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),arm=arm,step=step,scope=scope()),path)
def restore(path,arm,frozen,step):
    d=torch.load(path,map_location='cpu',weights_only=True)
    require(d['arm']==arm and d['step']==step and d['scope']==scope(),'continuation scope')
    m,o,rng=r.init(arm,frozen);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);rng.setstate(d['rng']);torch.set_rng_state(d['torch_rng']);return m,o,rng
def main(parent,previous,audit,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);cap=min([3600]+[x for x in (soft,hard) if x!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    verified=authenticate(audit,previous);slot,frozen=old.parents(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    ledger=Ledger63(out/'ledger.sqlite');ledger.seed(verified);p=pools()
    require(all(p['fresh']) and all(p['legacy']),'empty class')
    (out/'fixtures.json').write_bytes(canonical(fixtures()))
    for arm in r.ARMS:
        ledger.reserve('continuation-'+arm,arm,MORE,REPLAY,(MORE+REPLAY)*8*64,1200)
        start=time.process_time();d=out/arm;d.mkdir()
        m,o,rng=r.restore(pathlib.Path(previous)/arm/'checkpoint.pt',arm,frozen,r.STEPS)
        require(equal(load_file(str(pathlib.Path(previous)/arm/'weights.safetensors')),m.state_dict()),'parent weights')
        advance(m,o,rng,arm,p,MORE-REPLAY)
        save(d/'recovery.pt',m,o,rng,arm,r.STEPS+MORE-REPLAY)
        a=advance(m,o,rng,arm,p,REPLAY);save(d/'checkpoint.pt',m,o,rng,arm,r.STEPS+MORE)
        z,zo,zr=restore(d/'recovery.pt',arm,frozen,r.STEPS+MORE-REPLAY);b=advance(z,zo,zr,arm,p,REPLAY)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and rng.getstate()==zr.getstate(),'recovery')
        (d/'recovery.pt').unlink()
        save_file({k:v.detach().clone().contiguous() for k,v in m.state_dict().items()},str(d/'weights.safetensors'))
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(all(int(s['step'])==r.STEPS+MORE for s in o.state_dict()['state'].values()),'optimizer continuation')
        e,inf=evaluate(m,slot);cpu=time.process_time()-start
        report=dict(arm=arm,scope=scope(),primary_updates=MORE,replay_updates=REPLAY,cumulative_primary=r.STEPS+MORE,positions=(MORE+REPLAY)*8*64,cpu_seconds=cpu,recovery_bit_exact=True,evaluation=e,inference=inf,training_admission=0)
        (d/'benchmark.json').write_text(json.dumps(report,indent=2))
        ledger.finish('continuation-'+arm,MORE,REPLAY,report['positions'],cpu)
        print('F63_CONTINUATION',arm,json.dumps(dict(semantic_gate=e['semantic_gate'],inference=inf,panels={k:v['calibrated'] for k,v in e['panels'].items()})),flush=True)
    (out/'ledger.json').write_text(json.dumps(ledger.report(),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
