"""Private F61 review queue and authenticated receipt verification.
Never grants source or final evaluation admission."""
import hashlib,json,pathlib,sqlite3
from review60 import Review60,reconcile
from review55 import private_file,require
from review59 import verify_export
from model import canonical
class Review61(Review60):
    def tree_queue(self,tree,limit=100):
        require(isinstance(tree,str) and bool(tree) and type(limit)==int and 1<=limit<=100,'tree/limit')
        with sqlite3.connect(self.db) as db:done=dict(db.execute('SELECT id,decision FROM decisions'))
        return [dict(id=i,split=r['split'],decision=done.get(i,'pending')) for i,r in self.items.items() if r['tree']==tree][:limit]
def receipt(root,index_pin,registry_pin,packets,now=None):
    """Private receipt binds exact signed packet bytes and trusted registry/index pins."""
    root=pathlib.Path(root);require(isinstance(packets,list) and 1<=len(packets)<=32 and len(set(packets))==len(packets),'packets')
    result=reconcile(root,index_pin,registry_pin,packets,now)
    hashes=sorted(hashlib.sha256(private_file(root,n).read_bytes()).hexdigest() for n in packets)
    payload=dict(schema='flash-private-review-receipt-v1',index_sha256=index_pin,registry_sha256=registry_pin,packet_sha256=hashes,summary=result)
    return dict(payload=payload,receipt_sha256=hashlib.sha256(canonical(payload)).hexdigest(),training_admission=0,final_evaluation_admission=0)
def verify_receipt(root,index_pin,registry_pin,packets,expected,now=None):
    actual=receipt(root,index_pin,registry_pin,packets,now)
    require(actual==expected,'receipt mismatch')
    return actual
