import json, random, unittest
from pathlib import Path
import torch
import retention_v8 as v

class RetentionTests(unittest.TestCase):
    def test_dataset_disjoint(self):
        old,new,val,ev=v.dataset()
        self.assertEqual((len(old),len(new),len(val),len(ev['new_final'])),(3509,3240,60,60))
        self.assertFalse({r['prompt'] for r in old+new+val}&{r['prompt'] for rows in ev.values() for r in rows})
    def test_fixed_shape_and_replay(self):
        old,new,_,_=v.dataset(); _,tok=v.source_state(Path('large-v7'))
        for k in (16,24):
            rng=random.Random(83); a=v.v7.pick(v.v7.groups(old),rng,k); b=v.v7.pick(v.v7.groups(new),rng,32-k)
            self.assertTrue(all(r in old for r in a));self.assertTrue(all(r in new for r in b))
            x,y=v.fixed_batch(a+b,tok);self.assertEqual(tuple(x.shape),(32,64));self.assertEqual(x.shape,y.shape)
    def test_selection_and_integrity(self):
        for name in ('large-v8-half','large-v8-heavy'):
            p=Path(name); m=json.loads((p/'manifest.json').read_text());s=torch.load(p/'optimizer.pt',weights_only=True);b=torch.load(p/'best.pt',weights_only=True)
            self.assertEqual(s['steps'],250);self.assertEqual(b['steps'],m['selected_step']);self.assertEqual(b['steps'],max(m['history'],key=lambda x:x['correct'])['step'])
            self.assertEqual(s['identity'],b['identity']);self.assertFalse(m['production_ready'])
            for name,sha in m['files'].items():self.assertEqual(v.v6.digest(p/name),sha)
            loaded=v.v7.load_export(p/'model.safetensors',v.e.Tokenizer(json.loads((p/'tokenizer.json').read_text())),True)
            self.assertTrue(all(torch.equal(t,b['model'][k]) for k,t in loaded.state_dict().items()))
if __name__=='__main__': unittest.main()
