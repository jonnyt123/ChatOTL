import hashlib,json,unittest
import torch
from safetensors.torch import load_file
import factcopy27 as f, gate27 as g
class Tests(unittest.TestCase):
 def test_restored_adamw(self):
  model,opt,step=f.restore(f.ROOT,False);self.assertEqual(step,1500);original=load_file(str(f.ROOT/'fact23-state.safetensors'))
  for n,p in model.named_parameters():
   old=original['model.'+n];self.assertTrue(torch.equal(p[:old.shape[0]] if n=='qextra.weight' else p,old),n);self.assertEqual(int(opt.state[p]['step']),int(original[f'optim.{n}.step']))
 def test_exact_original(self):
  expected={'fact23-state.safetensors':'4a4af47004bbd68717c2d646f29eb0bdb590fb3fc621a40685a23c7beb717389','evidence26-state.safetensors':'c4ed1cf9261b1f8571b9b4b49fb564a10e85d61c5c15e793a7cca1841e8d6ef0'}
  for path,sha in expected.items():self.assertEqual(hashlib.sha256((f.ROOT/path).read_bytes()).hexdigest(),sha)
 def test_generation(self):
  b=json.loads((f.ROOT/'benchmark.json').read_text())
  for fmt in ('fp32','int8'):
   x=b[fmt];self.assertTrue(all(x[k]['exact']==x[k]['total'] for k in ('heldout60','shifted120','unseen120','prior_paraphrase120','prior_fresh180','unseen_schema120','missing120')));self.assertGreaterEqual(x['fresh_families180']['exact'],144);self.assertGreaterEqual(x['new_families180']['exact'],140)
 def test_evidence(self):
  b=json.loads((f.ROOT/'evidence27-benchmark.json').read_text())
  for fmt in ('fp32','int8'):
   x=b[fmt]['suites'];self.assertTrue(all(x[k]['correct']==x[k]['total'] for k in ('heldout60','shifted120','unseen120','prior_paraphrase120','prior_fresh180','schema120','prior_ambiguous','prior_missing_known')));self.assertEqual(x['independent22']['correct'],144);self.assertEqual(x['independent23']['correct'],140)
 def test_matched_splits(self):
  sets=[{r[0] for r in g.make(seed,i,100)} for i,seed in enumerate((27001,27002,27003))];self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]);self.assertFalse(set(g.SCHEMAS[0])&set(g.SCHEMAS[2]))
if __name__=='__main__':unittest.main()
