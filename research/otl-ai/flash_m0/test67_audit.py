"""Audit-only regression tests: no model training or dataset downloads."""
import copy,random,unittest
from unittest.mock import patch
import verify67 as v
class Audit67(unittest.TestCase):
    def test_parity_boundary(self):
        a=dict(max_delta=2e-5,agreement=32,count=32,pass_gate=True)
        v.parity(a,a)
        b=dict(a,max_delta=2.0001e-5)
        with self.assertRaises(ValueError):v.parity(a,b)
        b=dict(a,agreement=31)
        with self.assertRaises(ValueError):v.parity(a,b)
    def test_parity_failure_not_promoted(self):
        a=dict(max_delta=3e-5,agreement=32,count=32,pass_gate=False)
        v.parity(a,a)
        with self.assertRaises(ValueError):v.parity(a,dict(a,max_delta=1e-5,pass_gate=True))
    def test_natural_reproduction(self):
        a={'snli/test':dict(count=2,exact=1,cosine_by_label=[.1,.2,.3],masked_nll=2.,predictions=[dict(index=1,label=0,prediction=1)])}
        b=copy.deepcopy(a)
        b['snli/test']['masked_nll']+=1e-5
        v.compare_language(a,b)
        b['snli/test']['masked_nll']+=2e-5
        with self.assertRaises(ValueError):v.compare_language(a,b)
        b=copy.deepcopy(a);b['snli/test']['predictions'][0]['prediction']=0
        with self.assertRaises(ValueError):v.compare_language(a,b)
    def test_exposure_identity(self):
        def rows(source,n):
            return [dict(source=source,split='train',index=i,id='reused',label=i) for i in range(n)]
        batch=(rows('snli',3),rows('paws',2),[dict(text=f'route {i}') for i in range(8)], [([1,257],[-100,0])]*10)
        with patch.object(v.l,'STEPS',3),patch.object(v.l,'REPLAY',1),patch.object(v.l,'sample',return_value=batch):
            result=v.exposures(random.Random(1),{})
        self.assertEqual(result['primary'],dict(snli=9,paws=6,route=24,masked_targets=30))
        self.assertEqual(result['replay'],dict(snli=3,paws=2,route=8,masked_targets=10))
        self.assertEqual(result['unique_primary'],dict(snli=3,paws=2,route=8))
if __name__=='__main__':unittest.main()
