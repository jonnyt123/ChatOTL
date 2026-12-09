import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
import polynomial_v13 as p

class ScalarTests(unittest.TestCase):
    def test_signed_values_and_split(self):
        splits=p.v.dataset(); groups=[{tuple(sorted(r[:2])) for r in rows} for rows in splits]
        self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
        for rows in splits:
            x,y=p.values(rows)
            for (a,b,c,op),z in zip(x.tolist(),y.tolist()):
                self.assertEqual(z,(a+b+c,a-b-c,a*b)[op])
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            m=p.run(a,'bilinear',24,write=False)
            p.run(b,'bilinear',12,write=False)
            r=p.run(b,'bilinear',24,resume=True,write=False)
            self.assertTrue(torch.equal(m.weights,r.weights))
            with self.assertRaises(ValueError): p.run(b,'linear',25,resume=True,write=False)
    def test_exports_selection_and_composition(self):
        for mode in ('linear','bilinear'):
            path=Path(mode+'-mse-v13');report=json.loads((path/'manifest.json').read_text())
            for name,digest in report['files'].items(): self.assertEqual(hashlib.sha256((path/name).read_bytes()).hexdigest(),digest)
            selected=max(report['history'],key=lambda r:(r['correct'],-r['mse']))
            self.assertEqual(report['selected_step'],selected['step'])
            model=p.load(path/'model.safetensors',mode)
            self.assertEqual(p.score(model,p.v.dataset()[2]),report['scores']['fp32']['test'])
            self.assertEqual(p.composed_score(model),report['scores']['fp32']['composition'])
            self.assertEqual(p.compose(model,999,1,0),1000)
            self.assertEqual(p.compose(model,100,9,1),91)
            self.assertFalse(report['production_ready'])
if __name__=='__main__':unittest.main()
