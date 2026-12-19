import unittest
from collections import Counter
from panel91 import groups,rows
import plan91 as d


class RolePanel(unittest.TestCase):
    def test_pairs(self):
        for split,n in [('fit',3840),('test',1152)]:
            rs=rows(split)
            self.assertEqual(len(rs),n)
            self.assertEqual(len({(r['a'],r['b']) for r in rs}),n)
            self.assertEqual(Counter(r['label'] for r in rs),{0:n//3,1:n//3,2:n//3})
            self.assertLessEqual(max(len(r['a'].encode()) for r in rs),128)
            for block in groups(split):
                for t in (block[:3],block[3:]):
                    self.assertEqual(len({r['b'] for r in t}),1)
                    self.assertEqual(sorted(t[0]['a'].replace('.','').lower().split()),sorted(t[1]['a'].replace('.','').lower().split()))
                    self.assertEqual([r['label'] for r in t],[0,1,2])

    def test_isolation(self):
        f,t=d.sentences(rows('fit')),d.sentences(rows('test'))
        self.assertFalse(f&t or (f|t)&d.sentences(d.f90()))

    def test_schedule(self):
        for s in d.SEEDS:
            batches=d.plan(s)
            self.assertEqual(len(batches),600)
            self.assertEqual(len({b['role'] for b in batches}),600)
            for b in batches:
                self.assertEqual(len(set(b['natural'])),10)
                self.assertTrue(all(0<=j<20400 for j in b['natural']))
        self.assertEqual(d.POSITIONS,9961472)

    def test_objective(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed locally')
        from train91 import objective
        target=torch.tensor([0,1,2]*2+[0,1]*5)
        raw=torch.zeros(16,3,requires_grad=True)
        lp=raw.log_softmax(1)
        base=lp.detach()
        x=objective(lp,target,base,'ce')
        y=objective(lp,target,base,'contrast')
        self.assertAlmostEqual(float(y-x),.15,places=5)
        y.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
