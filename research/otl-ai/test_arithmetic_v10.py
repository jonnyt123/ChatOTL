import json, tempfile, unittest
from pathlib import Path
import torch
import arithmetic_v10 as v

class ArithmeticTests(unittest.TestCase):
    def test_dataset_and_digit_transform(self):
        replay,train,retain,valid,final,_=v.dataset()
        self.assertEqual(tuple(map(len,(replay,train,retain,valid,final))),(6749,640,51,60,60))
        self.assertEqual(v.digits('Calculate 105 - 23:'),'Calculate 1 0 5 - 2 3:')
        self.assertTrue(all(v.transformed(r)['answer']==r['answer'] for r in train+valid+final))
        self.assertFalse({r['prompt'] for r in train+replay+valid+retain}&{r['prompt'] for r in final})
    def test_batched_scoring_matches_reference(self):
        torch.set_num_threads(2)
        state,tok=v.v8.source_state(Path('distill-v9'));m=v.v7.model(tok,True);m.load_state_dict(state['model'])
        rows=v.dataset()[4][:12]
        self.assertEqual(v.score(m,rows,tok),v.e.score(m,rows,tok))
    def test_resume_and_reject_changed_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b';source=Path('distill-v9')
            m=v.run(source,a,284,'mixed',export=False)
            v.run(source,b,282,'mixed',export=False)
            r=v.run(source,b,284,'mixed',resume=True,export=False)
            self.assertTrue(all(torch.equal(p,r.state_dict()[k]) for k,p in m.state_dict().items()))
            with self.assertRaises(ValueError):v.run(source,b,285,'raw',resume=True,export=False)
    def test_export_integrity(self):
        for name in ('raw-v10','mixed-v10'):
            p=Path(name);m=json.loads((p/'manifest.json').read_text())
            for f,sha in m['files'].items():self.assertEqual(v.v6.digest(p/f),sha)
            best=torch.load(p/'best.pt',weights_only=True);last=torch.load(p/'optimizer.pt',weights_only=True)
            self.assertEqual(last['steps'],370);self.assertEqual(best['steps'],m['selected_step']);self.assertEqual(best['steps'],max(m['history'],key=lambda r:r['metric'])['step'])
            model=v.v7.load_export(p/'model.safetensors',v.e.Tokenizer(json.loads((p/'tokenizer.json').read_text())),True)
            self.assertTrue(all(torch.equal(t,best['model'][k]) for k,t in model.state_dict().items()))
            self.assertFalse(m['production_ready'])
if __name__=='__main__':unittest.main()
