import json, unittest
from pathlib import Path
import torch
import distill_v9 as v

class DistillTests(unittest.TestCase):
    def test_dataset_separation(self):
        old,new,retain,val,history=v.datasets()
        self.assertEqual((len(old),len(new),len(retain),len(val),len(history['final_v9'])),(3509,3240,51,60,60))
        self.assertFalse({r['prompt'] for r in old+new+retain+val}&{r['prompt'] for r in history['final_v9']})

    def test_wrong_teacher_tokens_have_no_distillation_weight(self):
        y=torch.tensor([[1,2,v.n.PAD]])
        student=torch.zeros(1,3,259,requires_grad=True)
        teacher=torch.zeros_like(student);teacher[0,0,1]=3;teacher[0,1,0]=3
        a,eligible,total=v.objective(student,teacher,y,.25)
        self.assertEqual((eligible,total),(1,2))
        b=teacher.clone();b[0,1,0]=10;b[0,2,4]=20
        self.assertTrue(torch.equal(a,v.objective(student,b,y,.25)[0]))
        a.backward();self.assertTrue(torch.isfinite(student.grad).all())

    def test_zero_weight_is_exact_ground_truth_control(self):
        torch.manual_seed(1)
        y=torch.tensor([[1,2,v.n.PAD]])
        s=torch.randn(1,3,259);t=torch.randn_like(s)
        actual,_,_=v.objective(s,t,y,0)
        self.assertTrue(torch.equal(actual,torch.nn.functional.cross_entropy(s.flatten(0,1),y.flatten(),ignore_index=v.n.PAD)))

    def test_saved_models_and_validation_selection(self):
        for directory in ('control-v9','distill-v9'):
            p=Path(directory);m=json.loads((p/'manifest.json').read_text())
            for name,sha in m['files'].items():self.assertEqual(v.v6.digest(p/name),sha)
            last=torch.load(p/'optimizer.pt',map_location='cpu',weights_only=True)
            best=torch.load(p/'best.pt',map_location='cpu',weights_only=True)
            self.assertEqual(last['steps'],280)
            self.assertEqual(best['steps'],max(m['history'],key=lambda r:r['metric'])['step'])
            self.assertEqual(last['identity'],best['identity'])
            tok=v.e.Tokenizer(json.loads((p/'tokenizer.json').read_text()))
            model=v.v7.load_export(p/'model.safetensors',tok,True)
            self.assertTrue(all(torch.equal(t,best['model'][k]) for k,t in model.state_dict().items()))
            self.assertFalse(m['production_ready'])

if __name__=='__main__':unittest.main()
