"""F63 budget reservations. Seed only from a verified retained snapshot.
A failed or interrupted reservation remains charged; no automatic refund.
This is a local single-writer ledger, not distributed quota enforcement."""
import sqlite3,pathlib,math
from model import require
PRIMARY_CAP=24000
ARM_CAP=6000
POSITION_CAP=49152000
CPU_CAP=43200
ARMS=('frozen','continue','factor','compose')
PIN='fb6a034f0a10e3101999f7f6f3e15ba0ae2028f1'
class Ledger63:
    def __init__(self,path):
        self.path=pathlib.Path(path)
        require(not self.path.is_symlink(),'ledger path')
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS work (id TEXT PRIMARY KEY, arm TEXT, primary_updates INTEGER, replay_updates INTEGER, positions INTEGER, cpu REAL, status TEXT)')
    def seed(self,verified):
        # The caller must independently authenticate the audit and retained snapshot.
        require(verified['snapshot']==PIN and verified['audit_passed'] is True,'verified snapshot required')
        require(verified['primary_updates']==6000 and verified['replay_updates']==60 and verified['positions']==3102720,'prior exposure')
        cpu=verified['cpu_seconds'];require(math.isfinite(cpu) and 0<=cpu<=3600,'prior cpu')
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            require(db.execute('SELECT COUNT(*) FROM work').fetchone()[0]==0,'already initialized')
            for arm in ARMS[1:]:
                db.execute('INSERT INTO work VALUES(?,?,?,?,?,?,?)',('prior-'+arm,arm,2000,20,1034240,cpu if arm=='continue' else 0,'complete'))
    def reserve(self,id,arm,primary,replay,positions,cpu):
        require(arm in ARMS[1:] and isinstance(id,str) and bool(id) and not id.startswith('prior-'),'arm/id')
        require(all(type(v)==int and v>=0 for v in (primary,replay,positions,cpu)) and primary>0 and cpu>0 and positions==(primary+replay)*8*64,'reservation bounds')
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            require(db.execute("SELECT COUNT(*) FROM work WHERE id LIKE 'prior-%'").fetchone()[0]==3,'unseeded')
            require(db.execute("SELECT COUNT(*) FROM work WHERE status!='complete'").fetchone()[0]==0,'unresolved work')
            a,p,c=db.execute('SELECT SUM(primary_updates),SUM(positions),SUM(cpu) FROM work').fetchone()
            u=db.execute('SELECT COALESCE(SUM(primary_updates),0) FROM work WHERE arm=?',(arm,)).fetchone()[0]
            require(a+primary<=PRIMARY_CAP and u+primary<=ARM_CAP and p+positions<=POSITION_CAP and c+cpu<=CPU_CAP,'budget exhausted')
            db.execute('INSERT INTO work VALUES(?,?,?,?,?,?,?)',(id,arm,primary,replay,positions,cpu,'reserved'))
    def finish(self,id,primary,replay,positions,cpu):
        require(all(type(v)==int and v>=0 for v in (primary,replay,positions)) and math.isfinite(cpu) and cpu>=0,'actual bounds')
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT primary_updates,replay_updates,positions,cpu,status FROM work WHERE id=?',(id,)).fetchone()
            require(row is not None and row[-1]=='reserved','reservation')
            require((primary,replay,positions)==row[:3] and cpu<=row[3],'actual exceeds or differs from reservation')
            db.execute("UPDATE work SET status='complete',cpu=? WHERE id=?",(cpu,id))
    def report(self):
        with sqlite3.connect(self.path) as db:
            db.row_factory=sqlite3.Row
            return [dict(x) for x in db.execute('SELECT * FROM work ORDER BY id')]
