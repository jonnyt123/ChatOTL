import unittest
from collections import Counter
import re
from panel92 import build
from panel91 import groups, rows
import plan92 as d


class F92(unittest.TestCase):
    def test_independent_panel(self):
        data=build()
        self.assertEqual(len(data),2304)
        self.assertEqual(len({(r['a'],r['b']) for r in data}),2304)
        self.assertEqual(Counter(r['label'] for r in data),{0:768,1:768,2:768})
        self.assertFalse(d.sentences(data)&d.sentences(rows('fit')+rows('test')))
        self.assertTrue(all('while ' in r['a'].lower() and len(r['a'].encode())<=128 for r in data))
        for i in range(0,len(data),3):
            a,b,c=data[i:i+3]
            self.assertEqual(a['b'],b['b'])
            self.assertEqual(a['b'],c['b'])
            self.assertEqual(Counter(re.findall(r'\w+',a['a'].lower())),Counter(re.findall(r'\w+',b['a'].lower())))
            self.assertEqual([a['label'],b['label'],c['label']],[0,1,2])

    def test_clauses(self):
        for b in groups('fit'):
            z=d.clauses(b)
            self.assertEqual(len(z),12)
            self.assertEqual(Counter(r['label'] for r in z),{0:2,1:8,2:2})
            for r,p,q in zip(b,z[::2],z[1::2],strict=True):
                self.assertEqual(p['b'],r['b'])
                self.assertEqual(q['b'],r['b'])
                self.assertEqual(sorted([p['label'],q['label']]),sorted([1,r['label']]))

    def test_schedule(self):
        natural=[dict(label=i%3) for i in range(20400)]
        for s in d.SEEDS:
            p=d.plan(s,natural)
            self.assertEqual(len(p),600)
            self.assertEqual(len({x['role'] for x in p}),600)
            self.assertEqual(len({j for x in p for j in x['natural']}),6000)
            for x in p:
                self.assertEqual([natural[i]['label'] for i in x['natural'][-3:]],[0,1,2])
        self.assertEqual(d.POSITIONS,17432576)

    def test_imbalance(self):
        natural=[dict(label=i%3) for i in range(20400)]
        for i in range(12000,16800):
            natural[i]['label']=0 if i<15611 else 1 if i<16286 else 2
        p=d.plan('a',natural)
        self.assertEqual([len({x['natural'][-3+y] for x in p}) for y in range(3)],[600,600,514])
        self.assertTrue(all(len(set(x['natural']))==10 for x in p))

    def test_objective(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable locally')
        from train92 import objective
        x=torch.zeros(16,3,requires_grad=True)
        p=x.log_softmax(1)
        z=torch.zeros(12,3,requires_grad=True)
        q=z.log_softmax(1)
        y=torch.tensor([0,1,2]*5+[0])
        ct=torch.tensor([0,2]+[1]*4+[0,2]+[1]*4)
        a=objective(p,y,p.detach(),p.detach(),q,ct,'rehearse')
        b=objective(p,y,p.detach(),p.detach(),q,ct,'clause')
        self.assertAlmostEqual(float(b-a),1.0986123,places=5)
        b.backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(z.grad).all())
