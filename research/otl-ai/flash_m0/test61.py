import unittest,tempfile,pathlib,torch,collections
import primitive61 as p
import copy60 as old
from run61 import Ledger,split_request
from review61 import Review61,receipt,verify_receipt
import test59
class PrimitiveTests(unittest.TestCase):
    def test_full_length_domain(self):
        self.assertEqual({len(r['symbols']) for r in p.train_rows('slot')},set(range(1,9)))
        for n in range(1,9):
            self.assertEqual({r['op'] for r in p.train_rows('slot') if len(r['symbols'])==n},set(p.PRIMS+('invent','unknown','zzunknown')))
    def test_archive_exclusion(self):
        prior={''.join(sorted(r['symbols'].lower())) for r in old.fixtures()+old.archived()}
        self.assertFalse(prior&{r['group'].lower() for r in p.rows()})
    def test_split_groups(self):
        groups={}
        for r in p.rows():self.assertEqual(groups.setdefault(r['group'],r['split']),r['split'])
    def test_compositions_disjoint(self):
        self.assertFalse({r['op'] for r in p.train_rows('slot')}&{r['op'] for r in p.rows() if r['split']=='composition'})
    def test_unknown_supervised(self):
        r=next(r for r in p.train_rows('slot') if r['op']=='zzunknown')
        self.assertEqual(old.instruction(r['instruction'])[0],0);self.assertEqual(r['targets'],[old.REJECT,old.END])
    def test_router_splits(self):
        rows=p.router_rows();self.assertEqual(len({r['text'].casefold() for r in rows}),len(rows))
        train=[r['text'] for r in rows if r['split']=='train']
        self.assertFalse(any(w in t.split() for words in p.TEST_WORDS for w in words for t in train))
    def test_relative_cache(self):
        torch.set_num_threads(1);m,_,_=p.init('relative')
        for n in (1,4,8):self.assertEqual(old.generate(m,'swap','abcdefgh'[:n],True),old.generate(m,'swap','abcdefgh'[:n],False))
    def test_parser_bounds(self):
        self.assertEqual(split_request('please reverse:A,B,C'),('please reverse','ABC'))
        for x in ('reverse:ABC','reverse:A,','reverse:A:B','reverse:A,B,C,D,E,F,G,H,I','reverse:'):
            with self.assertRaises(ValueError):split_request(x)
    def test_training_guard(self):
        m,o,r=p.init('slot')
        with self.assertRaises(ValueError):p.advance(m,o,r,'slot',p.rows(),0,1)
class LedgerTests(unittest.TestCase):
    def test_pending(self):
        with tempfile.TemporaryDirectory() as d:
            q=pathlib.Path(d)/'ledger';l=Ledger(q);l.reserve('baseline')
            with self.assertRaises(ValueError):Ledger(q).reserve('slot')
            l.finish('baseline',0,0,1,True);self.assertEqual(Ledger(q).report()[0]['actual_cpu'],1)
class ReviewTests(unittest.TestCase):
    setUp=test59.ReviewTests.setUp
    tearDown=test59.ReviewTests.tearDown
    make=test59.ReviewTests.make
    def test_tree_queue(self):
        r=Review61(self.root,self.src,self.pin);self.assertEqual(len(r.tree_queue('g')),1)
    def test_receipt(self):
        pin=self.make();r=receipt(self.root,self.pin,pin,['signed.json'])
        self.assertEqual(verify_receipt(self.root,self.pin,pin,['signed.json'],r),r)
        r['receipt_sha256']='0'*64
        with self.assertRaises(ValueError):verify_receipt(self.root,self.pin,pin,['signed.json'],r)
if __name__=='__main__':unittest.main()
