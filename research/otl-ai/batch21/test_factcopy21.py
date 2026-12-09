import unittest
import torch
import factcopy21 as f
from safetensors.torch import load_file
class Tests(unittest.TestCase):
    def test_base_identity(self):
        state=load_file(str(f.ROOT/'base-state.safetensors'));self.assertEqual(int(state['step'][0]),300);self.assertEqual(bytes(state['fingerprint'].tolist()).decode(),f.BASE_FINGER)
        state=load_file(str(f.ROOT/f.FILES[2]));self.assertEqual(int(state['step'][0]),600);self.assertEqual(bytes(state['fingerprint'].tolist()).decode(),f.FINGER)
        self.assertEqual(int(state['optim.emb.weight.step']),600);self.assertEqual(int(state['optim.qextra.weight.step']),300)
    def test_families_disjoint(self):
        self.assertFalse({s for forms in f.TRAIN_FORMS for s in forms}&{s for forms in f.FRESH_FORMS for s in forms})
    def test_unseen_copy_and_partial_schema(self):
        p,a,_,_=f.fresh()[0];x,q,y,v=f.encode(p,a);self.assertTrue(any(i>=f.V for i in y));self.assertTrue(any(i>=f.V for i in q));self.assertGreater(len(v),f.V)
        with self.assertRaises(ValueError):f.parse('<bos> records : a location x location y ; question : where is a ? answer :')
    def test_probabilities(self):
        import random
        rows=[f.augment(f.old.TRAIN[i],random.Random(i)) for i in range(4)];x,q,d,y,ext=f.batch(rows);m=f.load(f.ROOT/f.FILES[0]);p=m(x,q,d,ext).exp();self.assertTrue(torch.isfinite(p).all());self.assertTrue(torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),atol=1e-5))
    def test_known_regressions(self):
        for fmt in ('fp32','int8'):
            m=f.load(f.ROOT/f'fact21-{fmt}.safetensors')
            for p,a,_,_ in f.prior_paraphrases()[::12]+f.novel()[::12]+f.old.TEST[::6]:self.assertEqual(f.generate(m,p),a)
if __name__=='__main__':unittest.main()
