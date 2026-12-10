import unittest, random
import torch
import factcopy23 as f
from safetensors.torch import load_file
class Tests(unittest.TestCase):
 def test_initial_checkpoint_and_optimizer(self):
  m,o,step=f.restore(f.ROOT,False);d=load_file(str(f.ROOT/'fact22-state.safetensors'));self.assertEqual(step,900)
  for n,p in m.named_parameters():
   if n=='bag.weight':self.assertEqual(int(torch.count_nonzero(p)),0);continue
   prior=d['model.'+n];self.assertTrue(torch.equal(p[:prior.shape[0]] if n=='qextra.weight' else p,prior),n);self.assertEqual(int(o.state[p]['step']),int(d[f'optim.{n}.step']))
 def test_copy_probabilities(self):
  rows=[f.sample(random.Random(i)) for i in range(8)];x,q,d,y,v=f.batch(rows);m,_=f.setup();p=m(x,q,d,v).exp();self.assertTrue(torch.isfinite(p).all());self.assertTrue(torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),atol=1e-5))
 def test_regression_and_missing(self):
  for fmt in ('fp32','int8'):
   m=f.load(f.ROOT/f'fact23-{fmt}.safetensors')
   for rows in (f.novel(),f.prior_paraphrases(),f.novel_schema(),f.missing()):
    for p,a,_,_ in rows[::10]:self.assertEqual(f.generate(m,p),a)
 def test_schema_separation(self):self.assertFalse(set(f.SCHEMA_TRAIN)&set(f.SCHEMA_TEST))
if __name__=='__main__':unittest.main()
