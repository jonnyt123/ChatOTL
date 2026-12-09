import hashlib, json, tempfile, unittest
from pathlib import Path
import torch
import nano_v2 as n
from release_policy import Denied, Ledger, registry, route
class Tests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)
    def test_split(self):
        a,b=n.split(n.corpus()); self.assertFalse({x['prompt'] for x in a}&{x['prompt'] for x in b}); self.assertEqual(len(a)+len(b),2240)
        with self.assertRaises(ValueError): n.split(n.corpus()+[n.corpus()[0]])
        with self.assertRaises(ValueError): n.split([dict(n.corpus()[0],authorized=False)])
    def test_causal(self):
        m=n.Model().eval(); x=torch.randint(0,256,(1,12)); y=x.clone(); y[:,6:]=0
        with torch.no_grad(): torch.testing.assert_close(m(x)[:,:6],m(y)[:,:6],atol=1e-5,rtol=1e-5)
    def test_artifacts(self):
        p=Path('checkpoints-v2'); r=json.loads((p/'manifest.json').read_text()); self.assertFalse(r['production_ready']); self.assertEqual(r['resumed_from'],400); self.assertLess(r['final_loss'],r['initial_loss']); self.assertLess(abs(r['int8_loss']-r['final_loss']),.01)
        for f,v in r['files'].items(): self.assertEqual(n.sha((p/f).read_bytes()),v['sha256'])
    def test_registry(self):
        p=Path('registry.json'); models=registry(p,n.sha(p.read_bytes()))
        with self.assertRaises(Denied): registry(p,'bad')
        with self.assertRaises(Denied): route(models,'otl-nano-v2-experimental','pro',1)
        models['fixture']=dict(status='approved',quality_passed=True,safety_passed=True,license_reviewed=True,plans=['pro'],max_tokens=10,provider_model='fixture')
        self.assertEqual(route(models,'fixture','pro',10),'fixture')
        with self.assertRaises(Denied): route(models,'fixture','free',1)
        with self.assertRaises(Denied): route(models,'fixture','pro',11)
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(str(Path(d)/'db')); self.assertTrue(l.reserve('a','r','p',8,10)); self.assertFalse(l.reserve('a','r','p',8,10))
            with self.assertRaises(Denied): l.reserve('a','s','p',3,10)
            l.settle('a','r',4); l.settle('a','r',4); self.assertTrue(l.reserve('a','s','p',6,10)); self.assertTrue(l.reserve('b','s','p',10,10))
            with self.assertRaises(Denied): l.settle('a','r',5)
if __name__=='__main__': unittest.main()
