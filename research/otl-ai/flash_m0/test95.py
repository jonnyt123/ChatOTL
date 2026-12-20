import unittest
from types import SimpleNamespace
import plan95 as d

class F95(unittest.TestCase):
    def test_balanced(self):
        data=[dict(label=i%3) for i in range(20400)]
        for i in range(12000,16800):data[i]['label']=0 if i<15611 else 1 if i<16286 else 2
        for s in d.SEEDS:
            p=d.plan(s,data)
            self.assertEqual(len(p),600)
            self.assertEqual(len({b['role'] for b in p}),600)
            self.assertTrue(all(len(set(b['natural']))==10 for b in p))
            self.assertTrue(all([data[j]['label'] for j in b['natural'][-5:]]==[0,1,1,2,2] for b in p))
            self.assertEqual([sum(data[j]['label']==y for b in p for j in b['natural'][3:5]) for y in range(3)],[400]*3)
            self.assertEqual([len({j for b in p for j in b['natural'][-5:] if data[j]['label']==y}) for y in range(3)],[600,675,514])
        self.assertEqual(d.POSITIONS,17432576)

    def test_exclusion(self):
        held=[dict(index=i,group=str(i//3),sentence_sha256=[str(i//3),str(i+600)]) for i in range(1800)]
        c=SimpleNamespace(keys=lambda r:set(r['keys']))
        d.exclude([dict(index=1800,group='other',keys=['safe'])],[],held,c)
        for r in [dict(index=0,group='other',keys=['safe']),dict(index=1800,group='0',keys=['safe']),dict(index=1800,group='other',keys=['0'])]:
            with self.assertRaises(ValueError):d.exclude([r],[],held,c)
        with self.assertRaises(ValueError):d.exclude([], [dict(keys=['0'])],held,c)

    def test_conditional(self):
        try:import torch
        except ImportError:self.skipTest('torch unavailable locally')
        from train95 import nc_margin,objective
        z=torch.tensor([[3.,2.,0.],[3.,0.,2.]]).log_softmax(1)
        self.assertTrue(torch.allclose(nc_margin(z,torch.tensor([1,2])),torch.tensor([2.,2.])))
        y=torch.tensor([0,1,2]*3+[0,1]+[0,1,1,2,2])
        v=torch.randn(16,3,requires_grad=True)
        t=v.detach().log_softmax(1)
        c=torch.randn(12,3,requires_grad=True)
        ct=torch.tensor([0,2]+[1]*4+[0,2]+[1]*4)
        for mode in d.MODES:
            loss=objective(v.log_softmax(1),y,t,t,c.log_softmax(1),ct,mode)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(v.grad).all())
