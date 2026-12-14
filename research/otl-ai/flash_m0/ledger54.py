"""Foundation54 successor ledger; separate schema, no production authorization.
Single-host trusted-process prototype. Caller must preserve the sole ledger.
Reservations include replay positions and CPU and never refund unused budget.
"""
import sqlite3,pathlib,hashlib,math,uuid,re,os,resource,subprocess,sys,signal
from contextlib import contextmanager
from budget53 import ARMS,MAX_ARM,MAX_UPDATES,MAX_POSITIONS,MAX_CPU,require
def hexhash(s):return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None
def filehash(p):
    with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Ledger54:
    def __init__(self,path,identity,validation_hash):
        self.path=pathlib.Path(path)
        require(hexhash(identity) and hexhash(validation_hash),'invalid identity')
        require(not self.path.is_symlink(),'unsafe path')
        with self.tx() as db:
            db.execute('CREATE TABLE IF NOT EXISTS scope54 (id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT, validation_hash TEXT, halted TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS work54 (ticket TEXT PRIMARY KEY, arm TEXT, kind TEXT, updates INTEGER, positions INTEGER, cpu INTEGER, status TEXT, actual_updates INTEGER, actual_positions INTEGER, actual_cpu REAL, checkpoint TEXT, observed INTEGER DEFAULT 0)')
            db.execute('CREATE TABLE IF NOT EXISTS observations54 (ticket TEXT PRIMARY KEY, arm TEXT, checkpoint TEXT, validation_hash TEXT, bpb REAL, best REAL, plateau INTEGER)')
            db.execute('INSERT OR IGNORE INTO scope54 VALUES(1,?,?,NULL)',(identity,validation_hash))
            require(db.execute('SELECT identity,validation_hash FROM scope54').fetchone()==(identity,validation_hash),'identity mismatch')
    @contextmanager
    def tx(self):
        db=sqlite3.connect(self.path,timeout=15,isolation_level=None)
        try:
            db.execute('PRAGMA synchronous=FULL');db.execute('BEGIN IMMEDIATE');yield db;db.commit()
        except BaseException:db.rollback();raise
        finally:db.close()
    def totals(self,db):
        u,p,c,a=db.execute("SELECT COALESCE(SUM(CASE WHEN kind='primary' THEN updates ELSE 0 END),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0),COALESCE(SUM(actual_cpu),0) FROM work54").fetchone()
        return dict(primary_updates=u,reserved_positions=p,reserved_cpu_seconds=c,observed_cpu_seconds=a)
    def snapshot(self):
        with self.tx() as db:return {**self.totals(db),'halted':db.execute('SELECT halted FROM scope54').fetchone()[0],'pending':db.execute("SELECT COUNT(*) FROM work54 WHERE status='reserved'").fetchone()[0]}
    def reserve(self,arm,updates,positions,cpu,kind='primary'):
        require(arm in ARMS and kind in ('primary','replay'),'arm/kind')
        require(all(type(x)==int and x>0 for x in (updates,positions,cpu)),'reservation counts')
        # Charter remains context256; larger contexts require separately approved amendment.
        require(positions<=updates*8*256,'context256 position limit')
        with self.tx() as db:
            require(db.execute('SELECT halted FROM scope54').fetchone()[0] is None,'halted')
            require(db.execute("SELECT COUNT(*) FROM work54 WHERE status='reserved'").fetchone()[0]==0,'unresolved reservation')
            require(db.execute("SELECT COUNT(*) FROM work54 WHERE arm=? AND kind='primary' AND status='completed' AND observed=0",(arm,)).fetchone()[0]==0,'missing checkpoint observation')
            p=db.execute('SELECT plateau FROM observations54 WHERE arm=? ORDER BY rowid DESC LIMIT 1',(arm,)).fetchone()
            require(p is None or p[0]<2,'plateau')
            t=self.totals(db);used=db.execute("SELECT COALESCE(SUM(updates),0) FROM work54 WHERE arm=? AND kind='primary'",(arm,)).fetchone()[0]
            u=updates if kind=='primary' else 0
            require(t['primary_updates']<MAX_UPDATES and used+u<=MAX_ARM and t['primary_updates']+u<=MAX_UPDATES,'update cap')
            require(t['reserved_positions']+positions<=MAX_POSITIONS and t['reserved_cpu_seconds']+cpu<=MAX_CPU,'resource cap')
            ticket=uuid.uuid4().hex
            db.execute("INSERT INTO work54(ticket,arm,kind,updates,positions,cpu,status) VALUES(?,?,?,?,?,?,'reserved')",(ticket,arm,kind,updates,positions,cpu))
            return ticket
    def finish(self,ticket,updates,positions,cpu,checkpoint=None,success=True):
        require(type(updates)==type(positions)==int and min(updates,positions)>=0,'actual counts')
        require(type(cpu) in (int,float) and math.isfinite(cpu) and cpu>=0,'CPU')
        h=filehash(checkpoint) if checkpoint is not None else None
        with self.tx() as db:
            r=db.execute('SELECT updates,positions,cpu,status,kind FROM work54 WHERE ticket=?',(ticket,)).fetchone()
            require(r is not None and r[3]=='reserved','closed or unknown ticket')
            violation=updates>r[0] or positions>r[1] or cpu>r[2]
            ok=success and not violation and (r[4]!='primary' or (updates==r[0] and positions>=updates and h is not None))
            db.execute('UPDATE work54 SET status=?,actual_updates=?,actual_positions=?,actual_cpu=?,checkpoint=? WHERE ticket=?',('completed' if ok else 'failed',updates,positions,cpu,h,ticket))
            if not ok:db.execute("UPDATE scope54 SET halted=COALESCE(halted,'failed or over-budget execution')")
        require(ok,'execution failed; ledger halted')
    def observe(self,ticket,checkpoint,validation_path,bpb):
        require(type(bpb) in (int,float) and math.isfinite(bpb) and bpb>0,'invalid metric')
        h=filehash(checkpoint);v=filehash(validation_path)
        with self.tx() as db:
            identity,halted=db.execute('SELECT validation_hash,halted FROM scope54').fetchone()
            require(halted is None and v==identity,'validation manifest mismatch or halted')
            r=db.execute('SELECT arm,kind,status,checkpoint,observed FROM work54 WHERE ticket=?',(ticket,)).fetchone()
            require(r is not None and r[1:]==('primary','completed',h,0),'checkpoint/ticket mismatch or duplicate observation')
            require(db.execute('SELECT COUNT(*) FROM observations54 WHERE arm=? AND checkpoint=?',(r[0],h)).fetchone()[0]==0,'checkpoint already observed')
            prev=db.execute('SELECT best,plateau FROM observations54 WHERE arm=? ORDER BY rowid DESC LIMIT 1',(r[0],)).fetchone()
            best=bpb if prev is None else min(prev[0],bpb)
            plateau=0 if prev is None or (prev[0]-bpb)/prev[0]>=.0025 else prev[1]+1
            db.execute('INSERT INTO observations54 VALUES(?,?,?,?,?,?,?)',(ticket,r[0],h,v,bpb,best,plateau))
            db.execute('UPDATE work54 SET observed=1 WHERE ticket=?',(ticket,))
            return dict(best=best,plateau=plateau,stop_arm=plateau>=2)
    def abandon(self,ticket):
        with self.tx() as db:
            require(db.execute("UPDATE work54 SET status='abandoned' WHERE ticket=? AND status='reserved'",(ticket,)).rowcount==1,'unknown or closed')
            db.execute("UPDATE scope54 SET halted=COALESCE(halted,'unresolved reservation charged in full')")
    def stop(self,reason):
        require(reason in ('leakage','safety regression','nonfinite loss','owner stop'),'invalid stop')
        with self.tx() as db:db.execute('UPDATE scope54 SET halted=COALESCE(halted,?)',(reason,))
def trusted_probe(ledger,mode='short'):
    """Only two fixed workloads, no arbitrary commands or model training.
    Linux RLIMIT_CPU enforces child CPU hard limit; wait4 measures child user+system CPU.
    Single child, no descendants. Wall timeout kills stalled process.
    """
    require(mode in ('short','limit'),'invalid probe')
    ticket=ledger.reserve('small-bytes',1,1,2,kind='replay')
    code="import hashlib\nfor i in range(1000): hashlib.sha256(b'fixed fixture').digest()" if mode=='short' else "while True: pass"
    def setup():resource.setrlimit(resource.RLIMIT_CPU,(1,1))
    try:
        proc=subprocess.Popen([sys.executable,'-I','-c',code],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,preexec_fn=setup)
        import time
        end=time.monotonic()+8;timed_out=False
        while True:
            pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
            if pid:break
            if time.monotonic()>=end:
                proc.kill();pid,status,usage=os.wait4(proc.pid,0);timed_out=True;break
            time.sleep(.01)
        proc.returncode=os.waitstatus_to_exitcode(status)
        cpu=usage.ru_utime+usage.ru_stime
        success=proc.returncode==0 and not timed_out
        try:ledger.finish(ticket,0,0,cpu,success=success)
        except ValueError:
            if success:raise
        return {'mode':mode,'exit_code':proc.returncode,'cpu_seconds':cpu,'wall_timeout':timed_out,'snapshot':ledger.snapshot()}
    except BaseException:
        if ledger.snapshot()['pending']:ledger.abandon(ticket)
        raise
def authorize_real_training(*args,**kwargs):
    raise PermissionError('Foundation54: authentic independent review, complete relevant source approval and trusted real executor absent')
if __name__=='__main__':authorize_real_training()
