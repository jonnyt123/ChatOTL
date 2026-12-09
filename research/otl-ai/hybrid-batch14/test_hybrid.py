import unittest, tempfile, pathlib
import hybrid as h
class Tests(unittest.TestCase):
 def test_exact(self):
  self.assertEqual(h.exact('subtract 8 from 2'),-6)
  self.assertEqual(h.exact('999999999999 * 999999999999'),999999999998000000000001)
  self.assertEqual(h.exact('1000000000 - 1'),999999999)
  self.assertEqual(h.exact('sum of -10 and 2'),-8)
 def test_reject(self):
  for s in ['1+2; print(1)','__import__("os")','calculate 1234567890123 + 1','10 / 0','2 ** 1000','2+3 and send it']:
   self.assertIsNone(h.exact(s))
 def test_sources(self):
  self.assertEqual(h.retrieve('battery calibration')[0],'manual/battery')
  self.assertIsNone(h.retrieve('unknown unicorn'))
  self.assertIsNone(h.retrieve('unknown',{'a':'unknown','b':'unknown'}))
 def test_reload(self):
  with tempfile.TemporaryDirectory() as tmp:
   d=pathlib.Path(tmp);h.train(d)
   for f in ['fp32','int8']:
    self.assertEqual((d/f'router-{f}.safetensors').read_bytes(),(h.ROOT/f'router-{f}.safetensors').read_bytes())
 def test_hybrid(self):
  for f in ['fp32','int8']:
   r=h.Router(h.ROOT/f'router-{f}.safetensors')
   self.assertEqual(h.respond('sum of 837 and 429',r)['text'],'1266')
   self.assertEqual(h.respond('according to the manual, battery calibration',r)['source'],'manual/battery')
   self.assertEqual(h.respond('look up unknown unicorn',r)['kind'],'abstain')
   self.assertEqual(h.respond('x'*701,r)['kind'],'abstain')
if __name__=='__main__':unittest.main()
