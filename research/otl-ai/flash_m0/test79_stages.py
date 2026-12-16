import unittest
import torch
from numerical79 import adam_candidate
from numerical79_stages import transition,MODES,STAGES
from model import equal
class StageTests(unittest.TestCase):
    def test_reference_exact(self):
        w=torch.tensor([1.,2.]); g=torch.tensor([.1,-.2]); m=torch.tensor([.01,-.01]); v=torch.tensor([.001,.002])
        for step in (1,5961,5981):
            for mode in MODES[:2]:
                out,trace=transition(w,g,m,v,step,mode)
                self.assertTrue(equal(out,adam_candidate(w,g,m,v,step,mode=='expression_fp64')))
                self.assertEqual(tuple(trace),STAGES)
    def test_native_no_mutation(self):
        w=torch.tensor([1.,2.]); g=torch.tensor([.1,-.2]); m=torch.zeros_like(w); v=torch.zeros_like(w)
        initial=[z.clone() for z in (w,g,m,v)]
        out,trace=transition(w,g,m,v,1,'native_primitives')
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(initial,(w,g,m,v),strict=True)))
        self.assertTrue(all(torch.isfinite(z).all() for z in out))
    def test_scalar_candidate(self):
        w=torch.tensor([1.]); g=torch.tensor([.25]); z=torch.zeros_like(w)
        out,_=transition(w,g,z,z,1,'expression_fp64')
        expected=1.*(1-.00085*.01)-.00085*(.25/(.25+1e-8))
        self.assertAlmostEqual(out[2].item(),expected,places=7)
    def test_invalid_state(self):
        w=torch.ones(1)
        with self.assertRaises(ValueError):transition(w,w,w,-w,1,'expression_fp64')
        with self.assertRaises(ValueError):transition(w,w,w,w,0,'expression_fp64')

class RootParity(unittest.TestCase):
    def test_binary64_root(self):
        import math
        from numerical79 import fp
        x = torch.linspace(0, 1, 8193)
        v = x.square()
        v[1] = torch.finfo(torch.float32).tiny
        _, trace = transition(x, x, x, v, 4097, 'expression_fp64')
        second = v.double() * .999 + x.double().square() * (1 - .999)
        scalar = torch.tensor([math.sqrt(z) for z in second.tolist()], dtype=torch.float64)
        self.assertEqual(trace['sqrt'], fp(scalar))

    def test_untraced_path(self):
        from language79 import WORK
        self.assertEqual(WORK['primary'] + WORK['replay'], 24000)
        self.assertEqual(WORK['positions'], 24000 * 2048)
        w = torch.linspace(-1, 1, 513)
        for step in (1, 5960, 5980):
            args = (w, w.square(), w, w.abs(), step, 'expression_fp64')
            stored, trace = transition(*args, fingerprints=False)
            self.assertIsNone(trace)
            self.assertTrue(equal(stored, transition(*args)[0]))
