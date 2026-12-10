import hashlib,json,unittest
import numpy as np
import gate26 as g
class Tests(unittest.TestCase):
 def test_original_decoder(self):
  expected={'fact23-fp32.safetensors':'d151930542ac791eaa2257a6cd57b8c5d3351ad5d80ede2ed5577168ea902718','fact23-int8.safetensors':'7ae16803a6f97dad035b93aba158199c82773c2a887d8b952fd9c35dca92164e','fact23-state.safetensors':'4a4af47004bbd68717c2d646f29eb0bdb590fb3fc621a40685a23c7beb717389'}
  for name,digest in expected.items():self.assertEqual(hashlib.sha256((g.ROOT/name).read_bytes()).hexdigest(),digest)
 def test_split_separation(self):
  rows=[g.make(s,i,100) for i,s in enumerate((26001,26002,26003))];sets=[{x[0] for x in r} for r in rows];self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]);self.assertFalse(set(g.SCHEMAS[0])&set(g.SCHEMAS[2]))
 def test_matched_examples(self):
  rows=g.make(26001,0,50)
  for i in range(0,len(rows),5):
   a,b,c,d,e=rows[i:i+5];self.assertEqual(len({r[2] for r in (a,b,c,d,e)}),1);self.assertEqual(g.base.parse(a[0])[1],g.base.parse(b[0])[1]);self.assertEqual(g.base.parse(a[0])[1],g.base.parse(c[0])[1]);self.assertTrue(all(r[1]=='<eos>' for r in (b,c,d,e)))
 def test_historical_coverage(self):
  data=json.loads((g.ROOT/'evidence26-benchmark.json').read_text())
  for f in ('fp32','int8'):
   s=data[f]['suites'];self.assertTrue(all(s[k]['correct']==s[k]['total'] for k in ('heldout60','shifted120','unseen120','prior_paraphrase120','prior_fresh180','schema120','prior_ambiguous','prior_missing_known')));self.assertEqual(s['independent22']['correct'],144);self.assertEqual(s['independent23']['correct'],140)
 def test_probabilities(self):
  for f in ('fp32','int8'):
   p=g.probs(f,g.make(26003,2,50));self.assertTrue(np.isfinite(p).all());self.assertTrue(((p>=0)&(p<=1)).all())
if __name__=='__main__':unittest.main()
