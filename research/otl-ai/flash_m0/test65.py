import unittest,random,tempfile,pathlib,torch,sqlite3
import router65 as r
from model import equal
class Foundation65(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.rows=r.fixtures();cls.p=r.pools()
    def test_families(self):
        for d in (r.Q,r.D,r.D_SINGLE,r.T,r.DIRECT):
            a=[set(d[s]) for s in ('train','validation','test')]
            self.assertFalse(a[0]&a[1] or a[0]&a[2] or a[1]&a[2])
    def test_balanced_panels(self):
        for s in ('train','validation','lexical','template','combined'):
            rows=[x for x in self.rows if x['split']==s]
            counts=[sum(x['label']==k for x in rows) for k in range(5)]
            self.assertGreaterEqual(counts[0],10)
            self.assertEqual(counts,[counts[0]]*4+[counts[0]*4])
        self.assertGreater(sum(x['split']=='train' for x in self.rows),2000)
    def test_archives(self):
        self.assertEqual(len(self.rows),len({x['text'].casefold() for x in self.rows}))
        held={x['text'].casefold() for x in r.c.fixtures() if x['split']!='train'}
        self.assertTrue(held.issubset({x['text'].casefold() for x in self.rows if x['split'].startswith('archive')}))
        a,b=r.training();self.assertFalse(held&{x['text'].casefold() for x in a+b})
    def test_sampling(self):
        a=random.Random(65);b=random.Random(65)
        for _ in range(30):
            x=r.sample(a,self.p);self.assertEqual(x,r.sample(b,self.p))
            self.assertEqual(sorted(z['label'] for z in x),[0,0,1,1,2,2,3,3]+[4]*8)
            self.assertEqual(len({z['group'] for z in x[:8]}),1)
    def test_shared_init(self):
        a,_,_=r.init('byte');b,_,_=r.init('hybrid');c,_,_=r.init('composition')
        self.assertTrue(equal(a.state_dict(),{k:b.state_dict()[k] for k in a.state_dict()}))
        self.assertTrue(equal(b.state_dict(),c.state_dict()))
    def test_subword_padding(self):
        m,_,_=r.init('hybrid');x=torch.tensor([[2,3,4,0,0]])
        z=m.ngrams(x)
        self.assertEqual(tuple(z.shape),(1,5,48))
        self.assertTrue(torch.equal(z[:,2:],torch.zeros_like(z[:,2:])))
    def test_gradient(self):
        rows=r.sample(random.Random(65),self.p)
        for arm in r.ARMS:
            m,o,_=r.init(arm);loss=r.loss_for(m,rows,arm);loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters()))
            if arm!='byte':self.assertGreater(float(m.subword.weight.grad.abs().sum()),0)
    def test_composition(self):
        x,_=r.old.batch(r.sample(random.Random(65),self.p))
        a,_,_=r.init('hybrid');b,_,_=r.init('composition')
        a.eval();b.eval()
        with torch.no_grad():
            route,di,ca,*_=a.features(x);out=b(x)
        self.assertTrue(torch.allclose(out[:,:4],route[:,:4]+(ca[:,:,None]+di[:,None,:]).reshape(-1,4),atol=1e-6))
        self.assertTrue(torch.equal(out[:,4],route[:,4]))
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'ledger';db=r.ledger_open(path)
            r.reserve(db,'byte');db.close();db=sqlite3.connect(path)
            with self.assertRaises(ValueError):r.reserve(db,'hybrid')
            r.finish(db,'byte',1.)
            with self.assertRaises(sqlite3.IntegrityError):r.reserve(db,'byte')
            r.reserve(db,'hybrid');r.finish(db,'hybrid',2.);db.close()
    def test_budget(self):
        self.assertEqual(len(r.ARMS)+1,4);self.assertLessEqual(r.STEPS,6000)
        self.assertLessEqual(len(r.ARMS)*r.STEPS,24000)
        self.assertLessEqual(len(r.ARMS)*(r.STEPS+r.REPLAY)*r.BATCH*r.WIDTH,49152000)
if __name__=='__main__':unittest.main()
