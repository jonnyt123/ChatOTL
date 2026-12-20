import unittest
from types import SimpleNamespace
import plan96 as d

class F96(unittest.TestCase):
    def test_source_balance(self):
        natural=[dict(label=i%3,source='snli') for i in range(20400)]
        for i in range(12000,16800):natural[i]['label']=0 if i<15611 else 1 if i<16286 else 2
        natural.extend(dict(label=y,genre=g,source='mnli') for g in d.GENRES for y in range(3) for _ in range(200))
        for s in d.SEEDS:
            p=d.plan(s,natural)
            self.assertEqual(len(p),600)
            self.assertEqual(len({b['role'] for b in p}),600)
            self.assertTrue(all(len(set(b['natural']))==10 for b in p))
            self.assertTrue(all([natural[j]['label'] for j in b['natural']]==[0,1,2,0,1,2,0,1,2,1] for b in p))
            self.assertEqual(len({j for b in p for j in b['natural'][-4:]}),1800)
            self.assertEqual([sum(natural[j]['genre']==g for b in p for j in b['natural'][-4:]) for g in d.GENRES],[800]*3)
        self.assertEqual(d.POSITIONS,17432576)

    def test_pick_quarantine(self):
        def req(ok,msg):
            if not ok:raise ValueError(msg)
        c=SimpleNamespace(require=req,eligible=lambda r:True,keys=lambda r:set(r['keys']),groupkey=lambda r:r['group'])
        rows=[dict(genre='government',label=i%3,source='mnli',split='train',index=i,id=str(i),group=i,keys=[str(i),'x'+str(i)]) for i in range(12)]
        selected=d.pick(rows,{i:i%3 for i in range(9)}, {'0'},{1},('government',),1,c)
        self.assertEqual(len(selected),3)
        self.assertTrue(all(2<=r['index']<9 for r in selected))
        with self.assertRaises(ValueError):d.pick(rows,{i:i%3 for i in range(3)},{'0'},{1},('government',),1,c)
        with self.assertRaises(ValueError):d.pick(rows,{0:1},set(),set(),('government',),1,c)

    def test_neutral_gradients(self):
        try:import torch
        except ImportError:self.skipTest('torch unavailable locally')
        from train96 import objective
        y=torch.tensor([0,1,2]*5+[1])
        v=torch.randn(16,3,requires_grad=True)
        t=v.detach().log_softmax(1)
        c=torch.randn(12,3,requires_grad=True)
        ct=torch.tensor([0,2]+[1]*4+[0,2]+[1]*4)
        for mode in d.MODES:
            loss=objective(v.log_softmax(1),y,t,t,c.log_softmax(1),ct,mode)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(v.grad).all())
