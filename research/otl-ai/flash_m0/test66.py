import unittest,random,tempfile,pathlib,sqlite3,torch
import router66 as r
from model import equal
class Foundation66(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.rows=r.fixtures();cls.p=r.pools()
    def test_balanced(self):
        for s in ('train','validation','lexical','template','combined'):
            z=[x for x in self.rows if x['split']==s];n=[sum(x['label']==k for x in z) for k in range(5)]
            self.assertGreaterEqual(n[0],4);self.assertEqual(n,[n[0]]*4+[n[0]*4])
        self.assertGreater(sum(x['split']=='train' for x in self.rows),1600)
    def test_independent_families(self):
        self.assertFalse(set(r.concepts.DIRECT)&(set(r.ev.LEXICAL)|set(r.ev.VALIDATION)))
        self.assertFalse(set(r.ev.LEXICAL)&set(r.ev.VALIDATION))
        self.assertFalse(set(r.ev.TRAIN_WRAPS)&(set(r.ev.TEST_WRAPS)|set(r.ev.VAL_WRAPS)))
    def test_history(self):
        self.assertEqual(len(self.rows),len({x['text'].casefold() for x in self.rows}))
        previous={x['text'].casefold() for x in r.r.fixtures() if x['split']!='train'}
        held={x['text'].casefold() for x in self.rows if x['split']!='train'}
        self.assertTrue(previous.issubset(held))
        a,b=r.training();self.assertFalse(held&{x['text'].casefold() for x in a+b})
        self.assertTrue(all(x['source']=='historical_train' for x in b))
    def test_concepts(self):
        a,b=r.training();blocked={x['text'].casefold() for x in self.rows+a+b}
        groups=r.concept_rows();texts=[x['text'].casefold() for g in groups for x in g]
        self.assertGreaterEqual(len(groups),60);self.assertEqual(len(texts),len(set(texts)))
        self.assertFalse(set(texts)&blocked)
        self.assertTrue(all([x['label'] for x in g]==[0,1] for g in groups))
    def test_sampling(self):
        a=random.Random(66);b=random.Random(66);historical=0
        for _ in range(30):
            x,y=r.sample(a,self.p);self.assertEqual((x,y),r.sample(b,self.p))
            self.assertEqual(len(x),16);self.assertEqual(len(y),8)
            self.assertEqual(sorted(z['label'] for z in x),[0,0,1,1,2,2,3,3]+[4]*8)
            self.assertEqual([z['label'] for z in y],[0,1]*4)
            historical+=sum(z.get('source')=='historical_train' for z in x)
        self.assertGreater(historical,0)
    def test_matched_initialization(self):
        a,_,_=r.init('control')
        for arm in ('direction','retention'):
            b,_,_=r.init(arm);self.assertTrue(equal(a.state_dict(),b.state_dict()))
        self.assertEqual(sum(t.numel() for t in a.parameters()),70573)
    def test_gradients(self):
        x,y=r.sample(random.Random(66),self.p)
        for arm in r.ARMS:
            m,_,_=r.init(arm);loss=r.loss_for(m,x,y,arm);loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters()))
            self.assertGreater(float(m.direction.weight.grad.abs().sum()),0)
    def test_retention_weight(self):
        losses=torch.tensor([1.,3.])
        self.assertEqual(float(r.weighted(losses,torch.tensor([1.,1.]))),2.)
        self.assertAlmostEqual(float(r.weighted(losses,torch.tensor([1.,2.]))),7./3.,places=6)
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'ledger';db=r.ledger_open(path);r.reserve(db,'control');db.close()
            db=sqlite3.connect(path)
            with self.assertRaises(ValueError):r.reserve(db,'direction')
            r.finish(db,'control',1.)
            with self.assertRaises(sqlite3.IntegrityError):r.reserve(db,'control')
            r.reserve(db,'direction');r.finish(db,'direction',2.);db.close()
    def test_budget(self):
        self.assertEqual(len(r.ARMS)+1,4);self.assertEqual(r.ROUTE_BATCH+r.CONCEPT_BATCH,r.BATCH)
        self.assertEqual(len(r.ARMS)*(r.STEPS+r.REPLAY)*r.BATCH*r.WIDTH,27740160)
        self.assertLessEqual(r.STEPS,6000);self.assertLessEqual(len(r.ARMS)*r.STEPS,r.PRIMARY_CAP)
        self.assertLessEqual(27740160,r.POSITION_CAP)
if __name__=='__main__':unittest.main()
