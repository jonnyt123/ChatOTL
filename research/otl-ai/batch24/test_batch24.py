import unittest,random
import torch
from safetensors.torch import load_file
import factcopy24 as j,factcopy24f as f
class Tests(unittest.TestCase):
 def test_prior_checkpoint_and_optimizer(self):
  old=load_file(str(f.ROOT/'fact23-state.safetensors'))
  for mod in (j,f):
   model,opt,step=mod.restore(mod.ROOT,False);self.assertEqual(step,1500)
   for n,p in model.named_parameters():
    if n.startswith(('evidence.','abstain.')):continue
    original=old['model.'+n];self.assertTrue(torch.equal(p[:original.shape[0]] if n=='qextra.weight' else p,original),n);self.assertEqual(int(opt.state[p]['step']),int(old[f'optim.{n}.step']))
 def test_frozen_weights_unchanged(self):
  old=load_file(str(f.ROOT/'fact23-state.safetensors'));new=load_file(str(f.ROOT/'fact24f-state.safetensors'))
  for k,v in old.items():
   if k.startswith(('model.','optim.')):self.assertTrue(torch.equal(v,new[k]),k)
 def test_probabilities(self):
  for mod in (j,f):
   x,q,d,y,ext=mod.batch([mod.sample(random.Random(i)) for i in range(8)]);m,_=mod.setup();p=m(x,q,d,ext).exp();self.assertTrue(torch.isfinite(p).all());self.assertTrue(torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),atol=1e-5))
 def test_conflicts_are_observed_not_deleted(self):
  prompt='<bos> records : a location x ; a location y ; b location z ; question : where is a ? answer :';x,q,y,v=f.encode(prompt);self.assertEqual(len(x),3);self.assertEqual([r[-1] for r in x],[1,1,0])
 def test_actual_weight_formats(self):
  for mod,expect in ((j,('prior_missing_known',60)),(f,('prior_ambiguous',60))):
   for fmt in ('fp32','int8'):
    m=mod.load(mod.ROOT/mod.FILES[0 if fmt=='fp32' else 1]);rows=mod.earlier_negative('missing_known' if mod is j else 'ambiguous');self.assertEqual(sum(mod.generate(m,p)=='<eos>' for p,a,*_ in rows),expect[1])
if __name__=='__main__':unittest.main()
