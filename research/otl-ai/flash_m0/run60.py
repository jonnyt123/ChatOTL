"""F60 same-run structured-copy evaluation, frozen causal controls and resource ledger."""
import hashlib,json,pathlib,sys,os,resource,subprocess,time,sqlite3,signal
from copy60 import STEPS,REPLAY,scope,fixtures,archived,restore,execute,score,instruction,START
from learn58 import restore as restore58,score as score58
from learn59 import load as load59,score as score59
from ledger54 import filehash,require
from model import Tokenizer,BOS,USER,ASSISTANT
from cache57 import decode
import torch
ARMS=('slot','pointer','pointer-rehearsal')
CAPS={'baseline':(0,0,600),'inference':(0,0,600)}|{a:(STEPS+REPLAY,(STEPS+REPLAY)*8*26,600) for a in ARMS}
def baseline(parent,old,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    parent=pathlib.Path(parent);old=pathlib.Path(old);out=pathlib.Path(out);out.mkdir()
    require(filehash(parent)=='117a61614f16989baa166a022cdc1aca66fde0c5da7f0ef3b63ad8a571c52e6b','F58 hash')
    require(filehash(old/'continue/checkpoint.pt')=='195d7b227a9ea9a1f8a92592fc77e617ab69acfc3da7c9b6c744de056d27c5d0','F59 continue hash')
    require(filehash(old/'fresh/checkpoint.pt')=='675710e15398244d996b112d9a34daf15f9af2c0bc60e3066c98190521c30be3','F59 fresh hash')
    rows=fixtures();reports={}
    for arm in ('frozen','continue','fresh'):
        m,_,_=restore58(parent,400) if arm=='frozen' else load59(old/arm/'checkpoint.pt',1200,arm,parent)
        tok=Tokenizer();m.eval();cases={}
        for r in rows:
            d=decode(m,[BOS,USER]+tok.encode(r['prompt'])+[ASSISTANT],12,True)
            a=tok.decode(d['ids'],errors='replace')
            cases.setdefault(r['split'],[]).append(dict(id=r['id'],actual=a,expected=r['answer'],stop=d['stop_reason'],exact=a==r['answer'] and d['stop_reason']=='eos',malformed=not(a=='?' or bool(a) and all(c in r['symbols'] for c in a) and len(a)<=8),false_abstention=a=='?' and r['answer']!='?'))
        reports[arm]={p:dict(count=len(v),exact=sum(x['exact'] for x in v),eos=sum(x['stop']=='eos' for x in v),malformed=sum(x['malformed'] for x in v),false_abstention=sum(x['false_abstention'] for x in v),cases=v) for p,v in cases.items()}
    (out/'benchmark.json').write_text(json.dumps(dict(scope='raw prompt causal baselines; pointer receives structured operands; not matched interface',scores=reports,primary_updates=0,replay_updates=0),indent=2)+'\n')
@torch.inference_mode()
def inference(root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir()
    rows=[r for r in fixtures() if r['split']!='train'][:96];reports={}
    for arm in ARMS:
        m,_,_=restore(root/arm/'checkpoint.pt',arm,STEPS);m.eval()
        n=agree=0;delta=0.
        for r in rows:
            ins=torch.tensor([instruction(r['instruction'])]);lens=torch.tensor([len(r['symbols'])])
            prev=torch.tensor([[START]+r['targets'][:-1]])
            a=m(ins,lens,prev);state=c=None;bs=[]
            for j in range(prev.shape[1]):
                z,state,c=m.incremental(ins,lens,prev[:,j:j+1],state,c);bs.append(z)
            b=torch.cat(bs,1);delta=max(delta,float((a-b).abs().max()));n+=a.shape[1];agree+=int((a.argmax(-1)==b.argmax(-1)).sum())
        times={};pred={}
        for cache in (False,True):
            start=time.perf_counter();pred[cache]=[execute(m,r['instruction'],r['symbols'],False,cache) for r in rows];times[str(cache)]=time.perf_counter()-start
        require(pred[False]==pred[True] and n==agree and delta<=2e-5,'recurrent cache parity')
        reports[arm]=dict(teacher_forced_decisions=n,argmax_agreement=agree,max_delta=delta,greedy_agreement=len(rows),seconds=times,decisions_per_second={k:sum(len(z[2]) for z in pred[True])/v for k,v in times.items()})
    (out/'benchmark.json').write_text(json.dumps(dict(scope='GRU recurrent state reuse; not transformer KV',reports=reports,primary_updates=0,replay_updates=0),indent=2)+'\n')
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
def main(parent,old,out,db):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);db=pathlib.Path(db)
    for name in ('baseline',*ARMS,'inference'):
        l=Ledger(db);l.reserve(name)
        args=[sys.executable,str(pathlib.Path(__file__).with_name('copy60.py')),str(out/name),name] if name in ARMS else [sys.executable,__file__,name,*([parent,old,str(out/name)] if name=='baseline' else [str(out),str(out/name)])]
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
    (out/'ledger.json').write_text(json.dumps(dict(scope='isolated fixed-script single runner; structured positions, not LM tokens',reservations=rows,actual_cpu_seconds=sum(x['actual_cpu'] for x in rows),actual_updates=sum(x['actual_updates'] for x in rows),actual_positions=sum(x['actual_positions'] for x in rows),training_admission=0),indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='baseline':baseline(*sys.argv[2:])
    elif sys.argv[1]=='inference':inference(*sys.argv[2:])
    else:main(*sys.argv[1:])
