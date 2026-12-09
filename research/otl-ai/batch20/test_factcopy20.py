import unittest
import torch
import factcopy20 as f
class FactCopy(unittest.TestCase):
    def test_extended_vocabulary_and_all_candidates(self):
        prompt,answer,_,_=f.novel()[0]; x,q,y,v=f.encode(prompt,answer)
        self.assertEqual(len(x),15); self.assertEqual(sum(i[3] for i in x),3)
        self.assertTrue(any(i>=f.V for i in y)); self.assertGreater(len(v),f.V)
    def test_distribution_and_padding(self):
        rows=[f.augment(f.old.TRAIN[0],__import__('random').Random(3)),f.augment(f.old.TRAIN[1],__import__('random').Random(5))]
        x,q,d,y,ext=f.batch(rows); m,_=f.setup(); p=m(x,q,d,ext).exp();self.assertTrue(torch.isfinite(p).all());self.assertTrue(torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),atol=1e-5))
    def test_formats_and_unseen_entities(self):
        for fmt in ('fp32','int8'):
            m=f.load(f.ROOT/f'fact-{fmt}.safetensors')
            for p,a,_,_ in f.novel()[::20]:self.assertEqual(f.generate(m,p),a)
    def test_invalid_record(self):
        with self.assertRaises(ValueError):f.parse('<bos> records : invalid ; question : where is x ? answer :')
if __name__=='__main__':unittest.main()
