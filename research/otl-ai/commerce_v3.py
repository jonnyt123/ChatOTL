"""Isolated commercial policy reference; no live billing or provider access."""
import hashlib, hmac, json, secrets, sqlite3
from datetime import datetime, timezone
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from release_policy import Denied, transaction, route


def approved_registry(raw,signature,public_key):
    Ed25519PublicKey.from_public_bytes(public_key).verify(signature,raw)
    data=json.loads(raw)
    if data.get('schema')!=1 or not isinstance(data.get('models'),dict): raise Denied('Invalid registry')
    return data['models']

class Gateway:
    def __init__(self,path,pepper,models,limits):
        if len(pepper)<32: raise ValueError('Require private key pepper')
        self.path=path; self.pepper=pepper; self.models=models; self.limits=limits
        with transaction(path) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''CREATE TABLE IF NOT EXISTS accounts(id TEXT PRIMARY KEY,plan TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS keys(digest TEXT PRIMARY KEY,account TEXT NOT NULL,revoked INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS requests(account TEXT NOT NULL,id TEXT NOT NULL,period TEXT NOT NULL,model TEXT NOT NULL,fingerprint TEXT NOT NULL,reserved INTEGER NOT NULL,actual INTEGER,PRIMARY KEY(account,id));''')
    def digest(self,key): return hmac.new(self.pepper,key.encode(),hashlib.sha256).hexdigest()
    def set_plan(self,account,plan):
        if not account or plan not in self.limits: raise Denied('Unknown plan')
        with transaction(self.path) as db: db.execute('INSERT INTO accounts VALUES (?,?) ON CONFLICT(id) DO UPDATE SET plan=excluded.plan',(account,plan))
    def issue(self,account):
        key='otl_'+secrets.token_urlsafe(32)
        with transaction(self.path) as db:
            if not db.execute('SELECT 1 FROM accounts WHERE id=?',(account,)).fetchone(): raise Denied('Unknown account')
            db.execute('INSERT INTO keys(digest,account) VALUES (?,?)',(self.digest(key),account))
        return key
    def revoke(self,key):
        with transaction(self.path) as db: db.execute('UPDATE keys SET revoked=1 WHERE digest=?',(self.digest(key),))
    def reserve(self,key,request,model,tokens,payload):
        if not isinstance(request,str) or not 1<=len(request)<=128 or not isinstance(payload,bytes) or len(payload)>1000000: raise Denied('Invalid request')
        period=datetime.now(timezone.utc).strftime('%Y-%m'); fp=hashlib.sha256(payload).hexdigest()
        with transaction(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT a.id,a.plan FROM keys k JOIN accounts a ON a.id=k.account WHERE k.digest=? AND k.revoked=0',(self.digest(key),)).fetchone()
            if not row: raise Denied('Invalid API key')
            account,plan=row; target=route(self.models,model,plan,tokens)
            old=db.execute('SELECT model,fingerprint,reserved,actual FROM requests WHERE account=? AND id=?',(account,request)).fetchone()
            if old:
                if old[:3]!=(model,fp,tokens): raise Denied('Idempotency conflict')
                return None  # never dispatch twice, including after crash
            used=db.execute('SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM requests WHERE account=? AND period=?',(account,period)).fetchone()[0]
            if used+tokens>self.limits[plan]: raise Denied('Quota exceeded')
            db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,NULL)',(account,request,period,model,fp,tokens)); return account,target
    def settle(self,account,request,actual):
        # Trusted worker only: never accept counts from end users.
        if type(actual) is not int or actual<0: raise Denied('Invalid count')
        with transaction(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            r=db.execute('SELECT reserved,actual FROM requests WHERE account=? AND id=?',(account,request)).fetchone()
            if not r or actual>r[0] or r[1] not in (None,actual): raise Denied('Invalid settlement')
            db.execute('UPDATE requests SET actual=? WHERE account=? AND id=?',(actual,account,request))
