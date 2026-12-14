"""F61 fixed workloads with persistent reservations and frozen controls."""
import hashlib,json,pathlib,sys,os,resource,subprocess,time,sqlite3,signal,re
import torch
import primitive61 as p
import copy60 as old
from ledger54 import require,filehash
ARMS=p.ARMS
STEPS=p.STEPS;REPLAY=p.REPLAY;scope=p.scope
CAPS={'baseline':(0,0,600),'inference':(0,0,600)}|{a:(STEPS+REPLAY,(STEPS+REPLAY)*8*64,600) for a in ARMS}
PARENTS={'slot':'984ab5448391afc88e42a575f179ae2ac29c0133396da6a1ffbbe674f850bed6','pointer':'0a922fc46891be0e7d049d73ddd5903e954b9c09019b1823f746acd8e22d30e9'}
def baseline(parent,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    parent=pathlib.Path(parent);out=pathlib.Path(out);out.mkdir()
    reports={}
    for arm,h in PARENTS.items():
        path=parent/arm/'checkpoint.pt';require(filehash(path)==h,'parent hash')
        m,_,_=old.restore(path,arm,1000);reports[arm]=p.evaluate(m,arm)
    (out/'benchmark.json').write_text(json.dumps(dict(scores=reports,primary_updates=0,replay_updates=0),indent=2)+'\n')
def split_request(text):
    # Explicit colon/comma contract; no semantic operation lookup or target generation.
    require(isinstance(text,str) and len(text)<=100 and text.count(':')==1,'request syntax')
    ins,s=text.split(':');require(bool(re.fullmatch('[A-Za-z](,[A-Za-z]){0,7}',s)),'operands')
    require(0<len(ins.encode())<=64,'instruction')
    return ins,s.replace(',','')
def routed(router,m,text):
    ins,s=split_request(text)
    parts=ins.split('+');require(1<=len(parts)<=3,'program length')
    labels=[];trace=[]
    for part in parts:
        k=p.route(router,part);labels.append(k)
        if k==4:return '?','router_reject',labels,trace
        s,stop,seq=old.generate(m,p.PRIMS[k],s);trace+=seq
        if stop!='eos' or not s or '?' in s or len(s)>8:return s,'execution_failure',labels,trace
    return s,'eos',labels,trace
def route_panel():
    # Every router evaluation item paired with a new operand sequence.
    data=[]
    for j,r in enumerate(p.router_rows()):
        if r['split']=='train':continue
        s=''.join(chr(65+(j+k*3)%26) for k in range(1+j%8))
        label=r['label'];ix=old.indices(p.PRIMS[label] if label<4 else 'invalid',len(s))
        expected='?' if label==4 else ''.join(s[i] for i in ix[:-1])
        data.append(dict(id=r['id'],split=r['split'],text=r['text']+':'+','.join(s),expected=expected,label=label))
    return data
@torch.inference_mode()
def inference(root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir()
    router,_,_=p.restore(root/'router/checkpoint.pt','router');router.eval();reports={}
    panel=[r for r in p.rows() if r['split']=='fresh'][:96]
    for arm in ARMS[:-1]:
        m,_,_=p.restore(root/arm/'checkpoint.pt',arm);m.eval()
        total=agree=0;delta=0.;timings={};pred={}
        for r in panel:
            x,l,prev,y=old.batch([r]);a=m(x,l,prev);state=c=None;z=[]
            for j in range(prev.shape[1]):
                b,state,c=m.incremental(x,l,prev[:,j:j+1],state,c);z.append(b)
            b=torch.cat(z,1);delta=max(delta,float((a-b).abs().max()));total+=a.shape[1];agree+=int((a.argmax(-1)==b.argmax(-1)).sum())
        for cache in (False,True):
            start=time.perf_counter();pred[cache]=[old.generate(m,r['instruction'],r['symbols'],cache) for r in panel];timings[str(cache)]=time.perf_counter()-start
        cases=[]
        for r in route_panel():
            a,stop,labels,trace=routed(router,m,r['text'])
            cases.append(dict(id=r['id'],split=r['split'],expected=r['expected'],actual=a,stop=stop,route_correct=labels==[r['label']],exact=a==r['expected'] and stop in ('eos','router_reject')))
        # Composition through learned routing, not oracle operator lookup.
        comp=[]
        for r in p.rows():
            if r['split']!='composition':continue
            a,stop,labels,trace=routed(router,m,r['prompt'])
            comp.append(dict(id=r['id'],expected=r['answer'],actual=a,stop=stop,route_correct=labels==[p.PRIMS.index(k) for k in r['op'].split('+')],exact=a==r['answer'] and stop=='eos'))
        reports[arm]=dict(cache=dict(decisions=total,argmax=agree,max_delta=delta,greedy_matches=sum(a==b for a,b in zip(pred[False],pred[True])),count=len(panel),seconds=timings,decisions_per_second={k:sum(len(z[2]) for z in pred[True])/v for k,v in timings.items()},pass_gate=total==agree and pred[False]==pred[True] and delta<=2e-5),
            routed={s:dict(count=len(v),route_exact=sum(x['route_correct'] for x in v),exact=sum(x['exact'] for x in v),cases=v) for s in sorted({x['split'] for x in cases}) if (v:=[x for x in cases if x['split']==s])},
            composition=dict(count=len(comp),route_exact=sum(x['route_correct'] for x in comp),exact=sum(x['exact'] for x in comp),cases=comp))
    (out/'benchmark.json').write_text(json.dumps(dict(reports=reports,primary_updates=0,replay_updates=0,scope='explicit delimiter extraction; learned text classifier and neural primitive; not unrestricted NL'),indent=2)+'\n')
class Ledger:
    def __init__(self,path):
        self.path=pathlib.Path(path)
        require(not self.path.is_symlink(),'ledger path')
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS identity (id TEXT PRIMARY KEY)')
            id=hashlib.sha256(''.join(scope(a) for a in ARMS).encode()).hexdigest()
            db.execute('INSERT OR IGNORE INTO identity VALUES (?)',(id,))
            require(db.execute('SELECT id FROM identity').fetchall()==[(id,)],'ledger identity')
            db.execute('CREATE TABLE IF NOT EXISTS work (name TEXT PRIMARY KEY, updates INTEGER, positions INTEGER, cpu INTEGER, status TEXT, actual_updates INTEGER, actual_positions INTEGER, actual_cpu REAL)')
    def reserve(self,name):
        u,p,c=CAPS[name]
        with sqlite3.connect(self.path,isolation_level='IMMEDIATE') as db:
            db.execute('BEGIN IMMEDIATE')
            require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved reservation')
            totals=db.execute('SELECT COALESCE(SUM(updates),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0) FROM work').fetchone()
            require(all(x+y<=sum(v[i] for v in CAPS.values()) for i,(x,y) in enumerate(zip(totals,(u,p,c)))),'cap')
            db.execute("INSERT INTO work(name,updates,positions,cpu,status) VALUES(?,?,?,?,'reserved')",(name,u,p,c))
    def finish(self,name,u,p,c,ok):
        with sqlite3.connect(self.path,isolation_level='IMMEDIATE') as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT updates,positions,cpu,status FROM work WHERE name=?',(name,)).fetchone()
            require(row is not None and row[-1]=='reserved','reservation')
            success=ok and u==row[0] and 0<=p<=row[1] and 0<=c<=row[2]
            db.execute('UPDATE work SET status=?,actual_updates=?,actual_positions=?,actual_cpu=? WHERE name=?',('complete' if success else 'failed',u,p,c,name))
        require(success,'execution failed; reservation retained')
    def report(self):
        with sqlite3.connect(self.path) as db:
            db.row_factory=sqlite3.Row;return [dict(x) for x in db.execute('SELECT * FROM work ORDER BY rowid')]
def main(parent,out,db):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);db=pathlib.Path(db)
    for name in ('baseline',*ARMS,'inference'):
        l=Ledger(db);l.reserve(name)
        args=[sys.executable,str(pathlib.Path(__file__).with_name('primitive61.py')),str(out/name),name] if name in ARMS else [sys.executable,__file__,name,*([parent,str(out/name)] if name=='baseline' else [str(out),str(out/name)])]
        def setup():resource.setrlimit(resource.RLIMIT_CPU,(600,600))
        proc=subprocess.Popen(args,start_new_session=True,preexec_fn=setup)
        deadline=time.monotonic()+900
        try:
            while True:
                pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
                if pid:break
                if time.monotonic()>=deadline:
                    os.killpg(proc.pid,signal.SIGKILL);pid,status,usage=os.wait4(proc.pid,0);break
                time.sleep(.05)
            proc.returncode=os.waitstatus_to_exitcode(status);cpu=usage.ru_utime+usage.ru_stime
            if proc.returncode!=0:l.finish(name,0,0,cpu,False)
            d=json.loads((out/name/'benchmark.json').read_text())
            u=d.get('primary_updates',0)+d.get('replay_updates',0);p=d.get('primary',{}).get('positions',0)+d.get('replay',{}).get('positions',0)
            l.finish(name,u,p,cpu,True)
        except BaseException:
            if proc.returncode is None:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:os.waitpid(proc.pid,0)
                except ChildProcessError:pass
            raise
    rows=Ledger(db).report()
    (out/'ledger.json').write_text(json.dumps(dict(scope='isolated fixed-script single runner; structured and router positions, not LM tokens',reservations=rows,actual_cpu_seconds=sum(x['actual_cpu'] for x in rows),actual_updates=sum(x['actual_updates'] for x in rows),actual_positions=sum(x['actual_positions'] for x in rows),training_admission=0),indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='baseline':baseline(*sys.argv[2:])
    elif sys.argv[1]=='inference':inference(*sys.argv[2:])
    else:main(*sys.argv[1:])
