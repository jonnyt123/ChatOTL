import unittest,tempfile,pathlib,torch
import router62 as r
import primitive61 as p
from run62 import Ledger
from review62 import Review62,verified_progress
from review61 import receipt
import test59
class RouterTests(unittest.TestCase):
    def test_disjoint_exact(self):
        a=r.fixtures();self.assertEqual(len(a),len({x['text'].casefold() for x in a}))
    def test_lexical_families(self):
        a={s:{w for words in r.LEX[s] for w in words} for s in r.LEX}
        self.assertFalse(a['train']&a['validation'] or a['train']&a['test'] or a['validation']&a['test'])
    def test_template_families(self):
        a=r.fixtures();train={x['template'] for x in a if x['split']=='train'}
        self.assertFalse(train&{x['template'] for x in a if x['split'] in ('validation','test','template')})
    def test_archive_guard(self):
        held={x['text'].casefold() for x in p.router_rows() if x['split']!='train'}
        for arm in r.ARMS:self.assertFalse(held&{x['text'].casefold() for x in r.training(arm)})
    def test_rehearsal(self):
        import random
        a=r.choose(random.Random(62),'rehearsal',r.training('rehearsal'))
        self.assertEqual(sum(x['kind']=='rehearsal' for x in a),2)
    def test_calibration_only(self):
        with self.assertRaises(ValueError):r.calibrate([dict(split='test',label=0)],[[1,0,0,0,0]])
    def test_metrics(self):
        a=[dict(label=0),dict(label=1),dict(label=4),dict(label=2)]
        b=[[.9,.025,.025,.025,.025],[.9,.025,.025,.025,.025],[.9,.025,.025,.025,.025],[.1,.1,.1,.1,.6]]
        z=r.metrics(a,b,.8);self.assertEqual((z['exact'],z['wrong_accepted'],z['false_accept'],z['false_reject']),(1,1,1,1))
    def test_rejection(self):
        self.assertEqual(r.predict([.6,.1,.1,.1,.1],.8),4)
        self.assertEqual(r.predict([.6,.1,.1,.1,.1],.5),0)
    def test_shapes(self):
        torch.set_num_threads(1)
        for arm in r.ARMS:
            m,_,_=r.init(arm);x,y=r.batch(r.training(arm)[:8]);self.assertEqual(tuple(m(x).shape),(8,5))
    def test_training_guard(self):
        m,o,s=r.init('cnn')
        with self.assertRaises(ValueError):r.advance(m,o,s,'cnn',r.fixtures(),0,1)
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(pathlib.Path(d)/'ledger');l.reserve('frozen')
            with self.assertRaises(ValueError):l.reserve('cnn')
            l.finish('frozen',0,0,1,True);self.assertEqual(l.report()[0]['actual_cpu'],1)
class ReviewTests(unittest.TestCase):
    setUp=test59.ReviewTests.setUp
    tearDown=test59.ReviewTests.tearDown
    make=test59.ReviewTests.make
    def test_progress(self):
        a=Review62(self.root,self.src,self.pin);self.assertEqual(a.progress()['splits']['train']['pending'],1)
        pin=self.make();e=receipt(self.root,self.pin,pin,['signed.json'])
        self.assertEqual(verified_progress(self.root,self.pin,pin,['signed.json'],e)['training_admission'],0)
if __name__=='__main__':unittest.main()
