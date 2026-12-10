import hashlib,json,unittest
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import gate25 as g,paired25 as p
class Tests(unittest.TestCase):
 def test_base_bytes(self):
  expected={'fact23-fp32.safetensors':'d151930542ac791eaa2257a6cd57b8c5d3351ad5d80ede2ed5577168ea902718','fact23-int8.safetensors':'7ae16803a6f97dad035b93aba158199c82773c2a887d8b952fd9c35dca92164e','fact23-state.safetensors':'4a4af47004bbd68717c2d646f29eb0bdb590fb3fc621a40685a23c7beb717389'}
  for name,digest in expected.items():self.assertEqual(hashlib.sha256((g.ROOT/name).read_bytes()).hexdigest(),digest)
 def test_disjoint(self):
  rows=[g.make(s,i,n) for i,(s,n) in enumerate([(2502,3000),(2504,600),(2505,600)])];sets=[{r[0] for r in x} for x in rows];self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]);self.assertFalse(set(g.SCHEMAS[0])&set(g.SCHEMAS[2]))
 def test_matched_evidence(self):
  rows=p.matched(987,10)
  for i in range(0,len(rows),3):
   a,b,c=rows[i:i+3];self.assertEqual(a[2],b[2]);self.assertEqual(a[2],c[2]);self.assertEqual(b[1],'<eos>');self.assertEqual(c[1],'<eos>');self.assertEqual(g.base.parse(a[0])[1],g.base.parse(b[0])[1]);self.assertEqual(g.base.parse(a[0])[1],g.base.parse(c[0])[1])
 def test_conservative_qualification(self):
  data=json.loads((g.ROOT/'gate-benchmark.json').read_text())
  for fmt in ('fp32','int8'):
   s=data[fmt]['suites'];self.assertTrue(all(s[k]['correct']==s[k]['total'] for k in ('heldout60','shifted120','unseen120','prior_paraphrase120','prior_fresh180','schema120','prior_ambiguous')));self.assertEqual(s['independent22']['correct'],144);self.assertEqual(s['independent23']['correct'],140);self.assertEqual(s['fresh600']['false_abstain'],0)
 def test_actual_weight_probabilities(self):
  rows=g.make(2505,2,20)
  for fmt in ('fp32','int8'):
   for values in (g.probs(fmt,rows),p.probs(p.load(fmt),rows)):self.assertTrue(np.isfinite(values).all());self.assertTrue(((values>=0)&(values<=1)).all())
if __name__=='__main__':unittest.main()
