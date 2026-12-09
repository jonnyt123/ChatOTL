import unittest,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import router17 as r
class Tests(unittest.TestCase):
 def test_disjoint(self):
  train={s for s,y in r.dataset()}; cal={r.norm(s) for s,k in r.examples(r.CAL)}; test={r.norm(s) for s,k in r.examples(r.TEST)}
  self.assertFalse(train&cal or train&test or cal&test)
 def test_features(self):
  a=r.feat('calculate 12 + 8');b=r.feat('calculate 99 + 31');np.testing.assert_array_equal(a,b);self.assertEqual(a.shape,(r.DIM,))
  self.assertTrue(np.isfinite(r.feat('x'*50000)).all())
 def test_reload_quantization(self):
  a=r.Router(r.ROOT/'router-fp32.safetensors');b=r.Router(r.ROOT/'router-int8.safetensors')
  for s,k in r.examples(r.TEST):
   self.assertEqual(a.predict(s)[0],b.predict(s)[0]);self.assertLess(abs(a.predict(s)[1]-b.predict(s)[1]),.02)
 def test_resume(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);r.fit(p,113);r.fit(p,450,True)
   for f in ['router-fp32.safetensors','router-int8.safetensors','training-state.safetensors']:self.assertEqual((p/f).read_bytes(),(r.ROOT/f).read_bytes(),f)
   with self.assertRaises(ValueError):r.fit(p,449,True)
 def test_calibration(self):
  a=r.calibration(r.Router(r.ROOT/'router-fp32.safetensors'));self.assertLessEqual(a['nll_after'],a['nll_before']);self.assertTrue(a['qualified'])
if __name__=='__main__':unittest.main()
