"""Persistent single-host reservation ledger for the proposed Flash pilot.
Foundation53 runs simulations only. No training launcher or approval path.
Reservations are charged before work; crash or retry never refunds resources.
CPU seconds are reserved worst-case bounds, not a measured hard CPU limiter.
A future trusted executor must enforce the reservation with OS controls.
"""
import sqlite3, pathlib, re, uuid, math
from contextlib import contextmanager
ARMS=('small-bytes','small-pairs','medium-bytes','medium-pairs')
MAX_ARM=6000;MAX_UPDATES=24000;MAX_POSITIONS=49152000;MAX_CPU=43200
def require(c,m):
    if not c:raise ValueError(m)
class Ledger:
    def __init__(self,path,identity):
        require(isinstance(identity,str) and re.fullmatch('[a-f0-9]{64}',identity) is not None,'pilot identity hash')
        self.path=pathlib.Path(path);self.identity=identity
        require(not self.path.is_symlink(),'unsafe ledger path')
        with self.tx() as db:
            db.execute('CREATE TABLE IF NOT EXISTS pilot (id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT NOT NULL, halted TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS reservations (ticket TEXT PRIMARY KEY, arm TEXT NOT NULL, kind TEXT NOT NULL, updates INTEGER NOT NULL, positions INTEGER NOT NULL, cpu INTEGER NOT NULL, status TEXT NOT NULL, actual_updates INTEGER, actual_positions INTEGER, actual_cpu REAL)')
            db.execute('CREATE TABLE IF NOT EXISTS validation (arm TEXT PRIMARY KEY, best REAL NOT NULL, plateau INTEGER NOT NULL)')
            db.execute('INSERT OR IGNORE INTO pilot(id,identity,halted) VALUES(1,?,NULL)',(identity,))
            require(db.execute('SELECT identity FROM pilot WHERE id=1').fetchone()[0]==identity,'ledger identity mismatch')
    @contextmanager
    def tx(self):
        db=sqlite3.connect(self.path,timeout=15,isolation_level=None)
        try:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE');yield db;db.commit()
        except BaseException:db.rollback();raise
        finally:db.close()
    def totals(self,db):
        u,p,c=db.execute("SELECT COALESCE(SUM(CASE WHEN kind='primary' THEN updates ELSE 0 END),0),COALESCE(SUM(positions),0),COALESCE(SUM(cpu),0) FROM reservations").fetchone()
        return {'primary_updates':u,'positions':p,'reserved_cpu_seconds':c}
    def snapshot(self):
        with self.tx() as db:
            out=self.totals(db);out['halted']=db.execute('SELECT halted FROM pilot').fetchone()[0]
            out['active']=db.execute("SELECT COUNT(*) FROM reservations WHERE status='reserved'").fetchone()[0]
            out['by_arm']=dict(db.execute("SELECT arm,SUM(updates) FROM reservations WHERE kind='primary' GROUP BY arm"))
            return out
    def reserve(self,arm,updates,positions,cpu_seconds,kind='primary'):
        require(arm in ARMS and kind in ('primary','replay'),'invalid arm or kind')
        require(all(type(x)==int and x>0 for x in (updates,positions,cpu_seconds)),'invalid reservation')
        require(positions<=updates*8*256,'positions exceed per-update bound')
        with self.tx() as db:
            require(db.execute('SELECT halted FROM pilot').fetchone()[0] is None,'pilot halted')
            require(db.execute("SELECT COUNT(*) FROM reservations WHERE status='reserved'").fetchone()[0]==0,'unresolved reservation; recover or halt')
            require(db.execute('SELECT plateau FROM validation WHERE arm=?',(arm,)).fetchone()!=(2,),'arm plateau')
            t=self.totals(db)
            used=db.execute("SELECT COALESCE(SUM(updates),0) FROM reservations WHERE arm=? AND kind='primary'",(arm,)).fetchone()[0]
            require(t['primary_updates']<MAX_UPDATES and t['positions']<MAX_POSITIONS and t['reserved_cpu_seconds']<MAX_CPU,'pilot limit reached')
            require(used+(updates if kind=='primary' else 0)<=MAX_ARM,'arm update cap')
            require(t['primary_updates']+(updates if kind=='primary' else 0)<=MAX_UPDATES,'pilot update cap')
            require(t['positions']+positions<=MAX_POSITIONS,'position cap')
            require(t['reserved_cpu_seconds']+cpu_seconds<=MAX_CPU,'CPU reservation cap')
            ticket=uuid.uuid4().hex
            db.execute("INSERT INTO reservations(ticket,arm,kind,updates,positions,cpu,status) VALUES(?,?,?,?,?,?,'reserved')",(ticket,arm,kind,updates,positions,cpu_seconds))
            return ticket
    def finish(self,ticket,updates,positions,cpu_seconds,success=True):
        require(type(updates)==type(positions)==int and min(updates,positions)>=0,'invalid actual counts')
        require(type(cpu_seconds) in (int,float) and math.isfinite(cpu_seconds) and cpu_seconds>=0,'invalid actual CPU')
        with self.tx() as db:
            row=db.execute('SELECT updates,positions,cpu,status FROM reservations WHERE ticket=?',(ticket,)).fetchone()
            require(row is not None and row[3]=='reserved','unknown or closed reservation')
            violation=updates>row[0] or positions>row[1] or cpu_seconds>row[2]
            db.execute('UPDATE reservations SET status=?,actual_updates=?,actual_positions=?,actual_cpu=? WHERE ticket=?',('failed' if violation or not success else 'completed',updates,positions,cpu_seconds,ticket))
            if violation or not success:db.execute("UPDATE pilot SET halted='reservation violation or execution failure'")
        if violation:raise ValueError('execution exceeded reservation; permanently halted')
    def abandon(self,ticket):
        with self.tx() as db:
            require(db.execute("UPDATE reservations SET status='abandoned' WHERE ticket=? AND status='reserved'",(ticket,)).rowcount==1,'unknown or closed reservation')
            db.execute("UPDATE pilot SET halted='unresolved work abandoned; charged in full'")
    def stop(self,reason):
        require(reason in ('leakage','safety regression','nonfinite loss','owner stop'),'invalid stop reason')
        with self.tx() as db:db.execute('UPDATE pilot SET halted=COALESCE(halted,?)',(reason,))
    def observe_validation(self,arm,bpb):
        require(arm in ARMS and type(bpb) in (int,float) and math.isfinite(bpb) and bpb>0,'invalid validation')
        with self.tx() as db:
            require(db.execute('SELECT halted FROM pilot').fetchone()[0] is None,'pilot halted')
            require(db.execute("SELECT COUNT(*) FROM reservations WHERE arm=? AND status='completed' AND kind='primary'",(arm,)).fetchone()[0]>0,'no completed primary reservation')
            r=db.execute('SELECT best,plateau FROM validation WHERE arm=?',(arm,)).fetchone()
            require(r is None or r[1]<2,'arm already stopped')
            best=bpb if r is None else min(r[0],bpb)
            plateau=0 if r is None or (r[0]-bpb)/r[0]>=.0025 else r[1]+1
            db.execute('INSERT OR REPLACE INTO validation VALUES(?,?,?)',(arm,best,plateau))
            return {'best':best,'plateau':plateau,'stop_arm':plateau>=2}

def authorize_real_training(*args,**kwargs):
    raise PermissionError('Foundation53: no verified independent reviewer identities or approved dataset; real execution disabled')
