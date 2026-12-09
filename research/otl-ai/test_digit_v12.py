import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
import digit_v12 as v

class DigitTests(unittest.TestCase):
    def test_operand_separation_and_labels(self):
        splits=v.dataset();groups=[{tuple(sorted(r[:2])) for r in rows} for rows in splits]
        self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
        self.assertEqual(sum(map(len,groups)),55)
        for rows in splits:
            for a,b,c,op,label in rows:
                z=a+b+c if op==0 else a-b-c if op==1 else a*b
                digit,high=label%10,label//10
                self.assertEqual(digit-10*high if op==1 else digit+10*high,z)
    def test_resume_exact(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            model=v.run(a,'auxiliary',24,write_exports=False)
            v.run(b,'auxiliary',12,write_exports=False)
            resumed=v.run(b,'auxiliary',24,resume=True,write_exports=False)
            self.assertTrue(all(torch.equal(x,resumed.state_dict()[k]) for k,x in model.state_dict().items()))
            with self.assertRaises(ValueError):v.run(b,'joint',25,resume=True,write_exports=False)
    def test_export_integrity_and_selection(self):
        for name in ('joint-v12','auxiliary-v12'):
            p=Path(name);m=json.loads((p/'manifest.json').read_text())
            for f,h in m['files'].items():self.assertEqual(hashlib.sha256((p/f).read_bytes()).hexdigest(),h)
            last=torch.load(p/'optimizer.pt',weights_only=True);best=torch.load(p/'best.pt',weights_only=True)
            self.assertEqual(last['step'],600);self.assertEqual(best['step'],max(m['history'],key=lambda r:r['correct'])['step'])
            model=v.load_export(p/'model.safetensors')
            self.assertTrue(all(torch.equal(t,best['model'][k]) for k,t in model.state_dict().items()))
            self.assertEqual(v.evaluate(model,v.dataset()[2]),m['scores']['fp32']['test'])
            self.assertFalse(m['production_ready'])
if __name__=='__main__':unittest.main()
