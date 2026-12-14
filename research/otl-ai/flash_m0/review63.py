"""Private review queue summaries bound to authentic signed receipts.
No automatic enrollment, approvals, or training admission."""
from review62 import Review62,verified_progress
from review55 import require
class Review63(Review62):
    def pending_tree(self,tree,limit=100):
        require(type(limit)==int and 1<=limit<=100,'limit')
        # Filter before applying the limit so completed items cannot hide pending work.
        import sqlite3
        with sqlite3.connect(self.db) as db:done=dict(db.execute('SELECT id,decision FROM decisions'))
        require(isinstance(tree,str) and bool(tree),'tree')
        return [dict(id=i,split=row['split'],decision='pending') for i,row in sorted(self.items.items()) if row['tree']==tree and i not in done][:limit]
def authenticated_status(root,index_pin,registry_pin,packets,expected,now=None):
    s=verified_progress(root,index_pin,registry_pin,packets,expected,now)
    require(s['training_admission']==s['final_evaluation_admission']==0,'fail closed')
    return dict(s,policy='manual review only; no admission')
