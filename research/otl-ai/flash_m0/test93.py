import unittest
import plan93 as d


class F93(unittest.TestCase):
    def test_schedule(self):
        data=[dict(label=i%3) for i in range(20400)]
        for i in range(12000,16800):
            data[i]['label']=0 if i<15611 else 1 if i<16286 else 2
        for s in d.SEEDS:
            p=d.plan(s,data)
            self.assertEqual(len(p),600)
            self.assertEqual(len({x['role'] for x in p}),600)
            self.assertEqual(len({j for b in p for j in b['natural'][-5:-2]}),1800)
            self.assertEqual(len({b['natural'][-1] for b in p}),514)
            for b in p:
                self.assertEqual(len(set(b['natural'])),10)
                self.assertEqual([data[j]['label'] for j in b['natural'][-5:]],[0,0,0,1,2])
        self.assertEqual(d.POSITIONS,17432576)

    def test_gradient(self):
        try:import torch
        except ImportError:self.skipTest('torch unavailable locally')
        from train93 import objective,binary_margin
        raw=torch.zeros(16,3,requires_grad=True)
        cl=torch.zeros(12,3,requires_grad=True)
        p,q=raw.log_softmax(1),cl.log_softmax(1)
        y=torch.tensor([0,1,2]*3+[0,1]+[0,0,0,1,2])
        ct=torch.tensor([0,2]+[1]*4+[0,2]+[1]*4)
        a=objective(p,y,p.detach(),p.detach(),q,ct,'control')
        b=objective(p,y,p.detach(),p.detach(),q,ct,'conditional')
        self.assertGreater(float(b-a),0)
        b.backward()
        self.assertTrue(torch.isfinite(raw.grad).all() and torch.isfinite(cl.grad).all())
        self.assertLess(float(binary_margin(p[-5:],y[-5:])[0]),0)
        self.assertGreater(float(binary_margin(p[-5:],y[-5:])[-1]),0)

    def test_no_new_evaluation(self):
        from plan92 import clauses,groups
        self.assertEqual(len(clauses(groups('fit')[0])),12)
