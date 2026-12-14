import pathlib,tempfile,unittest,torch
from copy60 import fixtures,training,archived,indices,init,batch,generate,execute,choose,advance,N,END
from run60 import Ledger,CAPS
from review60 import Review60,reconcile
import test59
class CopyTests(unittest.TestCase):
    def test_disjoint_groups(self):
        rows=fixtures();groups={}
        for r in rows:self.assertEqual(groups.setdefault(r['group'],r['split']),r['split'])
        self.assertEqual(len({r['prompt'] for r in rows}),len(rows))
    def test_unseen_symbols(self):
        rows=fixtures();a=set(''.join(r['symbols'] for r in rows if r['split']=='train'));b=set(''.join(r['symbols'] for r in rows if r['split']=='symbols'));self.assertFalse(a&b)
    def test_unseen_compositions(self):
        rows=fixtures();a={r['op'] for r in rows if r['split']=='train'};b={r['op'] for r in rows if r['split']=='composition'};self.assertFalse(a&b)
    def test_archive_rehearsal(self):
        self.assertFalse({r['prompt'] for r in training('pointer-rehearsal')} & {r['prompt'] for r in archived() if r['split']=='archive58'})
    def test_targets(self):
        self.assertEqual(indices('swap+first',4),[3,END]);self.assertEqual(indices('bad',4),[9,END])
        for r in fixtures():self.assertEqual(r['targets'].count(END),1)
    def test_symbol_neutral(self):
        m,_,_=init('pointer');a=generate(m,'swap','abcd');b=generate(m,'swap','ijkl');self.assertEqual(a[2],b[2])
    def test_cache(self):
        torch.set_num_threads(1)
        for arm in ('slot','pointer','pointer-rehearsal'):
            m,_,_=init(arm);self.assertEqual(generate(m,'swap','abcd'),generate(m,'swap','abcd',False))
    def test_scope(self):
        m,o,r=init('slot')
        with self.assertRaises(ValueError):advance(m,o,r,fixtures(),0,1)
    def test_rehearsal_exposure(self):
        m,o,r=init('pointer-rehearsal');a=choose(r,m.arm,training(m.arm));self.assertEqual(sum(x['id'].startswith('rehearsal-') for x in a),2)
class LedgerTests(unittest.TestCase):
    def test_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'ledger';l=Ledger(p);l.reserve('baseline')
            with self.assertRaises(ValueError):Ledger(p).reserve('slot')
            l.finish('baseline',0,0,1,True);self.assertEqual(Ledger(p).report()[0]['actual_cpu'],1)
class ReviewTests(unittest.TestCase):
    setUp=test59.ReviewTests.setUp
    tearDown=test59.ReviewTests.tearDown
    make=test59.ReviewTests.make
    def test_queue(self):
        r=Review60(self.root,self.src,self.pin);self.assertEqual(len(r.queue('train')),1)
        r.decide('a','uncertain','test only');self.assertEqual(r.queue('train'),[]);self.assertEqual(r.summary()['counts']['train']['uncertain'],1)
    def test_reconcile(self):
        pin=self.make();r=reconcile(self.root,self.pin,pin,['signed.json']);self.assertEqual(r['blocked_trees'],1);self.assertEqual(r['training_admission'],0)
        with self.assertRaises(ValueError):reconcile(self.root,self.pin,pin,['signed.json','signed.json'])
if __name__=='__main__':unittest.main()
