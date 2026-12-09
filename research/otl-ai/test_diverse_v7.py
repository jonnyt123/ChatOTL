import json,random,unittest
from pathlib import Path
import torch
import diverse_v7 as v
class DiverseTests(unittest.TestCase):
    def test_disjoint(self):
        old,new,ev=v.curriculum()
        self.assertEqual(len(new),2200)
        self.assertEqual(len(ev['new_families']),112)
        self.assertFalse({r['prompt'] for r in old+new}&{r['prompt'] for rows in ev.values() for r in rows})
        self.assertEqual(len({r['prompt'] for r in old+new}),len(old+new))
    def test_replay_sampling(self):
        old,new,_=v.curriculum();rng=random.Random(71)
        a=v.pick(v.groups(old),rng,16);b=v.pick(v.groups(new),rng,16)
        self.assertEqual(len(a+b),32)
        self.assertTrue(all(r in old for r in a));self.assertTrue(all(r in new for r in b))
    def test_checkpoints(self):
        for directory in ['balanced-v7','uniform-v7','large-v7']:
            p=Path(directory);m=json.loads((p/'manifest.json').read_text())
            for name,sha in m['files'].items():self.assertEqual(v.v6.digest(p/name),sha)
            state=torch.load(p/'optimizer.pt',map_location='cpu',weights_only=True)
            self.assertEqual(state['steps'],m['steps']);self.assertEqual(state['identity'],m['identity'])
            self.assertFalse(m['production_ready'])
            self.assertEqual(set(m['scores']),{'fp32','int8_dequantized'})
if __name__=='__main__':unittest.main()
