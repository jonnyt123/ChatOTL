"""Persistent bounded synthetic experiment controller, separate from real pilot.
Single runner, fixed scripts, precharged reservations, wait4 CPU measurement.
Never opens or resets a real-training ledger. Interrupted reservations block reuse."""
import json,os,pathlib,resource,signal,sqlite3,subprocess,sys,time
from contextlib import contextmanager
from learn59 import STEPS,REPLAY,PARENT,scope
from ledger54 import require,filehash
LIMIT_CPU=2400;LIMIT_UPDATES=2*(STEPS+REPLAY);LIMIT_POSITIONS=LIMIT_UPDATES*8*256
class Ledger:
    def __init__(self,p):
        self.p=pathlib.Path(p)
        require(not self.p.is_symlink(),'unsafe ledger')
        with self.tx() as db:
            db.execute('CREATE TABLE IF NOT EXISTS scope (identity TEXT PRIMARY KEY)')
            db.execute('INSERT OR IGNORE INTO scope VALUES (?)',(scope()+PARENT,))
            require(db.execute('SELECT identity FROM scope').fetchall()==[(scope()+PARENT,)],'scope mismatch')
            db.execute('CREATE TABLE IF NOT EXISTS work (name TEXT PRIMARY KEY, updates INTEGER, positions INTEGER, cpu INTEGER, status TEXT, actual_updates INTEGER, actual_positions INTEGER, actual_cpu REAL)')
    @contextmanager
    def tx(self):
        db=sqlite3.connect(self.p,isolation_level=None,timeout=15)
        try:
            db.execute('PRAGMA synchronous=FULL');db.execute('BEGIN IMMEDIATE');yield db;db.commit()
        except BaseException:db.rollback();raise
        finally:db.close()
    def reserve(self,name,u,p,c):
        require(name in ('frozen','continue','fresh','inference'),'fixed arm')
        require((u,p,c)==((STEPS+REPLAY,(STEPS+REPLAY)*8*256,600) if name in ('continue','fresh') else (0,0,600)),'fixed caps')
        with self.tx() as db:
            require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved or failed reservation')
            totals=db.execute('SELECT COALESCE(SUM(updates),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0) FROM work').fetchone()
            require(all(a+b<=l for a,b,l in zip(totals,(u,p,c),(LIMIT_UPDATES,LIMIT_POSITIONS,LIMIT_CPU))),'aggregate cap')
            db.execute("INSERT INTO work(name,updates,positions,cpu,status) VALUES(?,?,?,?,'reserved')",(name,u,p,c))
    def finish(self,name,u,p,c,ok):
        with self.tx() as db:
            row=db.execute('SELECT updates,positions,cpu,status FROM work WHERE name=?',(name,)).fetchone()
            require(row is not None and row[-1]=='reserved','reservation mismatch')
            success=ok and all(0<=a<=b for a,b in zip((u,p,c),row[:3]))
            db.execute('UPDATE work SET status=?,actual_updates=?,actual_positions=?,actual_cpu=? WHERE name=?',('complete' if success else 'failed',u,p,c,name))
        require(success,'execution failed or exceeded cap; halted')
    def snapshot(self):
        with self.tx() as db:
            names=[x[1] for x in db.execute('PRAGMA table_info(work)')]
            return [dict(zip(names,r)) for r in db.execute('SELECT * FROM work ORDER BY rowid')]
def run(ledger,name,parent,out):
    train=name in ('continue','fresh');u=STEPS+REPLAY if train else 0
    ledger.reserve(name,u,u*8*256,600)
    script=pathlib.Path(__file__).with_name('infer59.py' if name=='inference' else 'learn59.py')
    target=out/name
    args=[str(parent),str(out),str(target)] if name=='inference' else [str(parent),str(target),name]
    def setup():resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    proc=subprocess.Popen([sys.executable,str(script),*args],start_new_session=True,preexec_fn=setup)
    deadline=time.monotonic()+900
    try:
        while True:
            pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
            if pid:break
            if time.monotonic()>=deadline:
                os.killpg(proc.pid,signal.SIGKILL);pid,status,usage=os.wait4(proc.pid,0);break
            time.sleep(.05)
        proc.returncode=os.waitstatus_to_exitcode(status);cpu=usage.ru_utime+usage.ru_stime
        if proc.returncode!=0:ledger.finish(name,0,0,cpu,False)
        d=json.loads((target/('inference.json' if name=='inference' else 'benchmark.json')).read_text())
        actual_u=d.get('primary_updates',0)+d.get('replay_updates',0)
        actual_p=d.get('primary',{}).get('positions',0)+d.get('replay',{}).get('positions',0)
        require(actual_u==u,'fixed updates mismatch')
        ledger.finish(name,actual_u,actual_p,cpu,True)
    except BaseException:
        if proc.returncode is None:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            try:os.waitpid(proc.pid,0)
            except ChildProcessError:pass
        raise
def main(parent,out,db):
    parent=pathlib.Path(parent);out=pathlib.Path(out);require(filehash(parent)==PARENT,'parent hash')
    out.mkdir(parents=True,exist_ok=False);p=pathlib.Path(db)
    for name in ('frozen','continue','fresh','inference'):run(Ledger(p),name,parent,out)
    r=Ledger(p).snapshot();require(all(x['status']=='complete' for x in r),'incomplete')
    (out/'ledger.json').write_text(json.dumps(dict(scope='single runner isolated synthetic ledger',reservations=r,actual_cpu_seconds=sum(x['actual_cpu'] for x in r),actual_updates=sum(x['actual_updates'] for x in r),actual_positions=sum(x['actual_positions'] for x in r),training_admission=0),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
