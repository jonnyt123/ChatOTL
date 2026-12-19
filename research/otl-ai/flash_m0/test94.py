import unittest
import plan94 as d


class F94(unittest.TestCase):
    def test_priority_and_budget(self):
        data=[dict(label=i%3) for i in range(20400)]
        for i in range(12000,16800):data[i]['label']=0 if i<15611 else 1 if i<16286 else 2
        old=[r['label'] for r in data[12000:]]
        recent=[(r+1)%3 if i<600 else r for i,r in enumerate(old)]
        z=dict(old=''.join(map(str,old)),recent=''.join(map(str,recent)))
        summary=d.mining_summary(data,old,recent)
        self.assertEqual(summary['high']['0']['lost'],600)
        for s in d.SEEDS:
            p=d.plan(s,data,z)
            self.assertEqual(len(p),600)
            self.assertEqual({b['natural'][-5] for b in p},set(range(12000,12600)))
            self.assertEqual(len({j for b in p for j in b['natural'][-5:-2]}),1800)
            self.assertEqual(len({b['natural'][-1] for b in p}),514)
            self.assertTrue(all(len(set(b['natural']))==10 for b in p))
        self.assertEqual(d.POSITIONS,17432576)

    def test_teacher(self):
        try:import torch
        except ImportError:self.skipTest('torch unavailable locally')
        from train94 import contextual_teacher
        a=torch.tensor([[3.,0.,0.],[0.,3.,0.],[0.,3.,0.],[0.,0.,3.]]).log_softmax(1)
        b=torch.tensor([[0.,3.,0.],[0.,5.,0.],[0.,0.,3.],[0.,3.,0.]]).log_softmax(1)
        z,valid=contextual_teacher(a,b,torch.tensor([0,1,0,1]))
        self.assertEqual(valid.tolist(),[True,True,False,True])
        self.assertTrue(torch.equal(z[0],a[0]) and torch.equal(z[1],b[1]) and torch.equal(z[3],b[3]))

    def test_risk(self):
        self.assertEqual([d.risk(0,a,b) for a,b in [(0,0),(1,0),(1,2),(0,1)]],[0,0,1,2])
