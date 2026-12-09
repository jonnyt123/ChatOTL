import json, unittest
from pathlib import Path
import torch
import otl
class Tests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)
    def test_causal(self):
        m=otl.Nano().eval(); x=torch.randint(0,256,(1,12)); y=x.clone(); y[:,6:]=0
        with torch.no_grad(): torch.testing.assert_close(m(x)[:,:6],m(y)[:,:6],atol=1e-5,rtol=1e-5)
    def test_provenance(self):
        with self.assertRaises(ValueError): otl.validate([{'text':'private'}])
        row=dict(text='original',source='author',license='MIT',authorized=True)
        self.assertEqual(otl.validate([row,row]),['original'])
    def test_split(self):
        a,b=otl.corpus(); self.assertFalse(set(a)&set(b))
    def test_checkpoints(self):
        p=Path('checkpoints'); r=json.loads((p/'manifest.json').read_text()); self.assertFalse(r['production_ready']); self.assertLess(r['final_loss'],r['initial_loss']); self.assertLess(r['int8_loss']-r['final_loss'],.1)
        for f in r['files']:
            import hashlib
            self.assertEqual(hashlib.sha256((p/f).read_bytes()).hexdigest(),r['files'][f]['sha256'])
        self.assertIsInstance(otl.generate(otl.load(p/'nano-int8.safetensors'),'Q: 1 + 1?\nA: '),str)
if __name__=='__main__': unittest.main()
