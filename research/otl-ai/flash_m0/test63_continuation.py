import unittest,tempfile,pathlib,random
from ledger63 import Ledger63,PIN
import continue63 as c
from review63 import Review63
import test59
class ContinuationTests(unittest.TestCase):
    def test_families(self):
        lex=[{w for a in c.LEX[s] for w in a}|set(c.BAD[s]) for s in ('train','validation','test')]
        tem=[set(c.T[s]) for s in ('train','validation','test')]
        for a in (lex,tem):
            self.assertFalse(a[0]&a[1] or a[0]&a[2] or a[1]&a[2])
    def test_archive(self):
        a=c.fixtures();self.assertEqual(len(a),len({x['text'].casefold() for x in a}))
        held={x['text'] for x in c.r.fixtures() if x['split']!='train'}
        self.assertTrue(held.issubset({x['text'] for x in a if x['split'].startswith('archive')}))
        train,legacy=c.training()
        self.assertGreater(sum(x['label']<4 for x in train),300)
        self.assertFalse(held&{x['text'] for x in train+legacy})
    def test_contrasts(self):
        a,_=c.training();negative={x['pair'] for x in a if x['label']==4}
        self.assertTrue(all(x['pair'] in negative for x in a if x['label']<4))
    def test_sampler(self):
        p=c.pools();rng=random.Random(1)
        for arm in c.r.ARMS:
            for _ in range(30):
                a=c.sampler(rng,arm,p)
                self.assertEqual(sorted(x['label'] for x in a),[0,1,2,3,4,4,4,4])
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'ledger';l=Ledger63(p)
            with self.assertRaises(ValueError):l.reserve('a','continue',1,0,512,1)
            l.seed(dict(snapshot=PIN,audit_passed=True,primary_updates=6000,replay_updates=60,positions=3102720,cpu_seconds=57))
            with self.assertRaises(ValueError):l.reserve('a','continue',4001,0,4001*512,1)
            l.reserve('a','continue',4000,20,4020*512,1200)
            l=Ledger63(p)
            with self.assertRaises(ValueError):l.reserve('b','factor',1,0,512,1)
            with self.assertRaises(ValueError):l.finish('a',4000,20,4020*512,1201)
            l.finish('a',4000,20,4020*512,20)
            with self.assertRaises(ValueError):l.reserve('b','continue',1,0,512,1)
            self.assertEqual(len(l.report()),4)
    def test_audit_pin(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'audit';p.write_text('{}')
            with self.assertRaises(ValueError):c.authenticate(p,d)
class ReviewTests(unittest.TestCase):
    setUp=test59.ReviewTests.setUp
    tearDown=test59.ReviewTests.tearDown
    make=test59.ReviewTests.make
    def test_pending_queue(self):
        a=Review63(self.root,self.src,self.pin)
        item=next(iter(a.items.values()))
        pending=a.pending_tree(item['tree'])
        self.assertTrue(pending)
        self.assertTrue(all(x['decision']=='pending' for x in pending))
        with self.assertRaises(ValueError):a.pending_tree(item['tree'],0)
if __name__=='__main__':unittest.main()
