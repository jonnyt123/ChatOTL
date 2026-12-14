"""F62 signed review receipt verification and local progress summary.
Reuses externally pinned registry, never grants admission."""
from review61 import Review61,verify_receipt
from review55 import require
class Review62(Review61):
    def progress(self):
        counts=self.summary()['counts']
        return dict(splits={s:dict(count=sum(v.values()),pending=v.get('pending',0),reviewed=sum(v.values())-v.get('pending',0),reject=v.get('reject',0),uncertain=v.get('uncertain',0)) for s,v in counts.items()},training_admission=0,final_evaluation_admission=0)
def verified_progress(root,index_pin,registry_pin,packets,expected,now=None):
    evidence=verify_receipt(root,index_pin,registry_pin,packets,expected,now)
    s=evidence['payload']['summary']
    require(s['training_admission']==s['final_evaluation_admission']==0,'admission must remain disabled')
    return dict(receipt_sha256=evidence['receipt_sha256'],counts=s['counts'],blocked_trees=s['blocked_trees'],distinct_signers=s['distinct_signers'],training_admission=0,final_evaluation_admission=0)
