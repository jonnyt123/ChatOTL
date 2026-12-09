"""Offline reference policy: no network, provider calls or customer billing."""
import hashlib, json, sqlite3
from pathlib import Path
from contextlib import closing, contextmanager

class Denied(ValueError): pass

def registry(path, trusted_sha):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=trusted_sha: raise Denied('Registry integrity mismatch')
    data=json.loads(raw)
    if data.get('schema')!=1 or not isinstance(data.get('models'),dict): raise Denied('Invalid registry')
    return data['models']

def route(models, model, plan, requested_tokens):
    m=models.get(model,{})
    if m.get('status')!='approved' or m.get('quality_passed') is not True or m.get('safety_passed') is not True or m.get('license_reviewed') is not True: raise Denied('Model not approved')
    if plan not in m.get('plans',[]): raise Denied('Plan not entitled')
    limit=m.get('max_tokens')
    if type(requested_tokens) is not int or type(limit) is not int or not 0<requested_tokens<=limit: raise Denied('Invalid token budget')
    target=m.get('provider_model')
    if not isinstance(target,str) or not target: raise Denied('Missing provider model')
    return target

@contextmanager
def transaction(path):
    with closing(sqlite3.connect(path)) as db, db:
        yield db

class Ledger:
    def __init__(self,path):
        self.path=path
        with transaction(path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS usage (user TEXT, request TEXT, period TEXT NOT NULL, reserved INTEGER NOT NULL, actual INTEGER, PRIMARY KEY(user,request))')
    def reserve(self,user,request,period,tokens,limit):
        if not all(isinstance(x,str) and x for x in (user,request,period)) or type(tokens) is not int or type(limit) is not int or not 0<tokens<=limit: raise Denied('Invalid reservation')
        with transaction(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT period,reserved,actual FROM usage WHERE user=? AND request=?',(user,request)).fetchone()
            if old:
                if old!=(period,tokens,None): raise Denied('Conflicting or completed request')
                return False
            used=db.execute('SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM usage WHERE user=? AND period=?',(user,period)).fetchone()[0]
            if used+tokens>limit: raise Denied('Token quota exceeded')
            db.execute('INSERT INTO usage VALUES (?,?,?,?,NULL)',(user,request,period,tokens)); return True
    def settle(self,user,request,actual):
        if type(actual) is not int or actual<0: raise Denied('Invalid actual usage')
        with transaction(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT reserved,actual FROM usage WHERE user=? AND request=?',(user,request)).fetchone()
            if not row or actual>row[0] or (row[1] is not None and row[1]!=actual): raise Denied('Invalid settlement')
            db.execute('UPDATE usage SET actual=? WHERE user=? AND request=?',(actual,user,request))
