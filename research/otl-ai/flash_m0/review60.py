"""F60 private review navigation and signed packet reconciliation.
No source text, decisions or actual key material exported publicly.
Only externally enrolled keys may contribute; no automated approval."""
from collections import Counter,defaultdict
import json,pathlib
from review_app58 import Review
from review59 import verify_export
from review55 import private_file,require
class Review60(Review):
    def queue(self,split=None,decision='pending',limit=25):
        import sqlite3
        require(split in (None,'train','validation') and decision in ('pending','accept','reject','uncertain','all'),'filter')
        require(type(limit)==int and 1<=limit<=100,'limit')
        with sqlite3.connect(self.db) as db:done=dict(db.execute('SELECT id,decision FROM decisions'))
        return [{'id':i,'split':r['split'],'decision':done.get(i,'pending')} for i,r in self.items.items()
                if (split is None or r['split']==split) and (decision=='all' or done.get(i,'pending')==decision)][:limit]
    def summary(self):
        import sqlite3
        with sqlite3.connect(self.db) as db:done=dict(db.execute('SELECT id,decision FROM decisions'))
        result=defaultdict(Counter)
        for i,r in self.items.items():result[r['split']][done.get(i,'pending')]+=1
        return {'counts':{k:dict(v) for k,v in result.items()},'training_admission':0}
def reconcile(root,index_pin,registry_pin,packets,now=None):
    root=pathlib.Path(root);require(isinstance(packets,list) and 1<=len(packets)<=32 and len(set(packets))==len(packets),'packet list')
    index=json.loads(private_file(root,'index.json').read_text());items={x['id']:x for x in index['items']}
    by=defaultdict(dict);signers=set()
    for p in packets:
        verify_export(root,index_pin,registry_pin,p,now)
        payload=json.loads(private_file(root,p).read_text())['payload'];s=payload['signer']
        require(s not in signers,'duplicate signer');signers.add(s)
        for d in payload['decisions']:by[d['id']][s]=d['decision']
    counts=Counter();blocked=set()
    for i,x in items.items():
        decisions=list(by[i].values())
        if 'reject' in decisions:counts['rejected']+=1;blocked.add(x['tree'])
        elif 'uncertain' in decisions:counts['uncertain']+=1;blocked.add(x['tree'])
        elif decisions.count('accept')>=2:counts['two_signed_accepts']+=1
        else:counts['pending']+=1
    eligible=sum(len(by[i])>=2 and set(by[i].values())=={'accept'} and x['tree'] not in blocked for i,x in items.items())
    return {'counts':dict(counts),'distinct_signers':len(signers),'blocked_trees':len(blocked),'two_accepts_without_blocked_tree':eligible,'identity_and_rights_clearance_required':True,'training_admission':0,'final_evaluation_admission':0}
