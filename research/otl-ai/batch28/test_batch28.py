import hashlib,json,unittest
import torch
from safetensors.torch import load_file
import factcopy28 as f,gate28 as g
class Tests(unittest.TestCase):
 def test_restored_optimizer(self):
  model,opt,step=f.restore(f.ROOT,False);self.assertEqual(step,1800);d=load_file(str(f.ROOT/'fact27-state.safetensors'))
  for n,p in model.named_parameters():
   old=d['model.'+n];self.assertTrue(torch.equal(p[:old.shape[0]] if n=='qextra.weight' else p,old),n)
   for key in ('step','exp_avg','exp_avg_sq'):
    old=d[f'optim.{n}.{key}'];new=opt.state[p][key];self.assertTrue(torch.equal(new[:old.shape[0]] if n=='qextra.weight' and key!='step' else new,old),n+' '+key)
 def test_original_hashes(self):
  for name,sha in {'fact27-state.safetensors':'b3da9eba5481981569084d486e3d6b8e5b9134ad610e0803a15c81ffd1d75253','evidence27-state.safetensors':'4caa55fb60a29bdc556a7f25ae87965c1574494a7ad3655f3d2ac66b1ffeb951'}.items():self.assertEqual(hashlib.sha256((f.ROOT/name).read_bytes()).hexdigest(),sha)
 def test_generation_regression(self):
  for fmt,s in json.loads((f.ROOT/'benchmark.json').read_text()).items():
   self.assertTrue(all(s[k]['exact']==s[k]['total'] for k in ('heldout60','shifted120','unseen120','prior_paraphrase120','prior_fresh180','unseen_schema120','missing120')));self.assertGreaterEqual(s['fresh_families180']['exact'],149);self.assertGreaterEqual(s['new_families180']['exact'],140);self.assertGreaterEqual(s['fresh27']['exact'],127)
 def test_evidence_regression(self):
  for fmt,s in json.loads((f.ROOT/'evidence28-benchmark.json').read_text()).items():
   x=s['suites'];self.assertTrue(all(x[k]['correct']==x[k]['total'] for k in ('heldout60','shifted120','unseen120','prior_paraphrase120','prior_fresh180','schema120','prior_ambiguous','prior_missing_known')));self.assertGreaterEqual(x['independent22']['correct'],144);self.assertEqual(x['independent23']['correct'],140)
 def test_split(self):
  sets=[{r[0] for r in g.make(seed,i,100)} for i,seed in enumerate((28001,28002,28003))];self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]);self.assertFalse(set(g.SCHEMAS[0])&set(g.SCHEMAS[2]))
if __name__=='__main__':unittest.main()
