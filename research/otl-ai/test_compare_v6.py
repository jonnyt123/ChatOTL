import random, tempfile, unittest
from pathlib import Path
import torch
import compare_v6 as v
class Comparison(unittest.TestCase):
    def test_probes_and_fixed_shape(self):
        _,tok,rows,evals,_=v.setup(Path('larger-v5'))
        self.assertEqual(len(evals['unseen_templates']),48)
        x,y=v.fixed_batch(rows[:32],tok)
        self.assertEqual(tuple(x.shape),(32,32));self.assertEqual(x.shape,y.shape)
    def test_balanced_sampling(self):
        rows=[{'task':'a'}]*1000+[{'task':'b'}];groups={'a':rows[:-1],'b':rows[-1:]}
        def count(mode):
            rng=random.Random(4)
            return sum(r['task']=='b' for _ in range(100) for r in v.sample(rows,groups,rng,mode))
        self.assertGreater(count('balanced'),500);self.assertLess(count('uniform'),20)
    def test_resume_exact(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'; source=Path('larger-v5')
            m=v.run(source,a,'balanced',1104,evaluate=False)
            v.run(source,b,'balanced',1102,evaluate=False)
            r=v.run(source,b,'balanced',1104,True,False)
            self.assertTrue(all(torch.equal(p,r.state_dict()[k]) for k,p in m.state_dict().items()))
            with self.assertRaises(ValueError):v.run(source,b,'uniform',1105,True,False)
if __name__=='__main__':unittest.main()
