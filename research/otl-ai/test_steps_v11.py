import json,tempfile,unittest
from pathlib import Path
import torch
import steps_v11 as v

class StepsTests(unittest.TestCase):
    def test_column_arithmetic(self):
        for a in range(101):
            for b in range(101):
                for op in ('+','-'):
                    if op=='-' and a<b:continue
                    rows=v.columns(a,b,op)
                    value=sum(d*10**i for i,(d,c) in enumerate(rows))
                    if op=='+':value+=rows[-1][1]*10**len(rows)
                    self.assertEqual(value,v.calc(a,b,op))
        self.assertEqual(v.columns(100,9,'-'),[(1,1),(9,1),(0,0)])
    def test_separation(self):
        replay,stages,retain,mastery,final=v.dataset()
        self.assertEqual((len(replay),len(mastery),len(final)),(7389,51,56))
        self.assertFalse({r['prompt'] for r in replay+[r for s in stages for p in s for r in p]+mastery+retain}&{r['prompt'] for r in final})
    def test_resume(self):
        source=Path('../batch10/mixed-v10')
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            m=v.run(source,a,374,'intermediate',export=False)
            v.run(source,b,372,'intermediate',export=False)
            restored=v.run(source,b,374,'intermediate',resume=True,export=False)
            self.assertTrue(all(torch.equal(t,restored.state_dict()[k]) for k,t in m.state_dict().items()))
            with self.assertRaises(ValueError):v.run(source,b,375,'direct',resume=True,export=False)
    def test_exports(self):
        for name in ('direct-v11','intermediate-v11'):
            p=Path(name);report=json.loads((p/'manifest.json').read_text())
            for f,h in report['files'].items():self.assertEqual(v.v6.digest(p/f),h)
            last=torch.load(p/'optimizer.pt',weights_only=True);best=torch.load(p/'best.pt',weights_only=True)
            self.assertEqual(last['steps'],410);self.assertEqual(best['steps'],370);self.assertEqual(last['stage'],0)
            tok=v.e.Tokenizer(json.loads((p/'tokenizer.json').read_text()))
            for file,state in [('model.safetensors',best),('last.safetensors',last)]:
                model=v.v7.load_export(p/file,tok,True)
                self.assertTrue(all(torch.equal(t,state['model'][k]) for k,t in model.state_dict().items()))
if __name__=='__main__':unittest.main()
