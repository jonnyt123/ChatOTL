import unittest
import torch
from numerical79 import reference_clip,adam_candidate,trace_forward
from compare79 import reconcile
import language71 as l
from model import equal
class Numeric79(unittest.TestCase):
    def test_reference_clip(self):
        g=torch.tensor([3.,4.]); n,clipped=reference_clip([g])
        self.assertEqual(n,5.); self.assertTrue(torch.equal(g,torch.tensor([3.,4.])))
        self.assertAlmostEqual(float(clipped[0].norm()),1.,places=5)
    def test_candidate_no_mutation(self):
        w=torch.tensor([1.,2.]); g=torch.tensor([.1,-.2]); z=torch.zeros_like(w)
        a=adam_candidate(w,g,z,z,1,True)
        self.assertTrue(torch.equal(w,torch.tensor([1.,2.])))
        self.assertTrue(torch.equal(z,torch.zeros(2)))
        self.assertTrue(all(torch.isfinite(t).all() for t in a))
    def test_authoritative_forward(self):
        torch.manual_seed(73031); m=l.BindingNet().eval()
        x,_=l.batch([dict(a='a dog runs',b='a dog walks')],True)
        y,trace=trace_forward(m,x)
        self.assertTrue(equal(y,m(*x))); self.assertIn('convolution',trace)
    def test_missing_cases_rejected(self):
        z=dict(optimizer_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False,cases={})
        with self.assertRaisesRegex(ValueError,'coverage'):reconcile(z,z)
