import tempfile,unittest
from pathlib import Path
import router18 as r, semantic18 as s
class Tests(unittest.TestCase):
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r.fit(p,111);r.fit(p,360,True)
            for name in ['router-fp32.safetensors','router-int8.safetensors','training-state.safetensors']:
                self.assertEqual((p/name).read_bytes(),(r.ROOT/name).read_bytes())
            with self.assertRaises(ValueError):r.fit(p,359,True)
    def test_intent_evaluation(self):
        x=r.evaluate();self.assertEqual(x['18-fp32']['fresh48']['scores'],x['18-int8']['fresh48']['scores']);self.assertEqual(x['18-fp32']['prior48']['correct'],37)
    def test_semantic_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s.fit(p)
            for name in ['semantic-fp32.safetensors','semantic-int8.safetensors']:self.assertEqual((p/name).read_bytes(),(s.ROOT/name).read_bytes())
    def test_semantic_eval(self):
        a=s.evaluate(s.ROOT/'semantic-fp32.safetensors');b=s.evaluate(s.ROOT/'semantic-int8.safetensors');self.assertEqual(a['positive_total'],24);self.assertEqual(a['negative_total'],12);self.assertGreaterEqual(a['top1'],a['selective_correct']);self.assertEqual(a['top1'],b['top1'])
if __name__=='__main__':unittest.main()
