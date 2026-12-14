"""F62 persistent fixed-workload runner. Separate from real pilot."""
import hashlib,json,pathlib,sys,os,resource,subprocess,time,sqlite3,signal
from router62 import ARMS,STEPS,REPLAY,scope
from ledger54 import require
CAPS={'frozen':(0,0,600)}|{a:(STEPS+REPLAY,(STEPS+REPLAY)*8*64,600) for a in ARMS}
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
    for name in ('frozen',*ARMS):
        l=Ledger(db);l.reserve(name)
        args=[sys.executable,str(pathlib.Path(__file__).with_name('router62.py')),str(parent),str(out/name),name]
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
    (out/'ledger.json').write_text(json.dumps(dict(scope='isolated fixed-script single runner; classifier padded byte positions, not LM tokens',reservations=rows,actual_cpu_seconds=sum(x['actual_cpu'] for x in rows),actual_updates=sum(x['actual_updates'] for x in rows),actual_positions=sum(x['actual_positions'] for x in rows),training_admission=0),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
