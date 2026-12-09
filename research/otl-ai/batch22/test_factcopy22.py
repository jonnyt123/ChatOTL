import unittest,random
import torch
from safetensors.torch import load_file
import factcopy22 as f
class Tests(unittest.TestCase):
    def test_prior_state_restored(self):
        m,opt,step=f.restore(f.ROOT,False);d=load_file(str(f.ROOT/'fact21-state.safetensors'))
        self.assertEqual(step,600)
        for n,p in m.named_parameters():
            if n=='field_match.weight':self.assertEqual(int(torch.count_nonzero(p)),0);continue
            original=d['model.'+n]
            self.assertTrue(torch.equal(p[:original.shape[0]] if n=='qextra.weight' else p,original),n)
            self.assertEqual(int(opt.state[p]['step']),int(d[f'optim.{n}.step']))
    def test_disjoint_schema_and_question_families(self):
        self.assertFalse(set(f.SCHEMA_TRAIN)&set(f.SCHEMA_TEST))
        self.assertFalse(set(sum(f.TRAIN_FORMS,[]))&set(sum(f.INDEPENDENT,[])))
        self.assertFalse(set(f.GENERIC_TRAIN)&set(f.GENERIC_TEST))
    def test_probability_and_copy_candidates(self):
        rows=[f.generic(random.Random(i),f.SCHEMA_TRAIN,f.GENERIC_TRAIN) for i in range(4)]
        x,q,d,y,ext=f.batch(rows);m,_=f.setup();p=m(x,q,d,ext).exp()
        self.assertTrue(torch.isfinite(p).all());self.assertTrue(torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),atol=1e-5))
        self.assertGreater(ext,f.V);self.assertTrue((x[:,:,4]>0).any())
    def test_preserved_regressions_and_unseen_fields(self):
        for fmt in ('fp32','int8'):
            m=f.load(f.ROOT/f'fact22-{fmt}.safetensors')
            for p,a,_,_ in f.novel()[::12]+f.prior_paraphrases()[::12]+f.novel_schema()[::12]:self.assertEqual(f.generate(m,p),a)
    def test_invalid_record(self):
        with self.assertRaises(ValueError):f.parse('<bos> records : a voltage x voltage y ; question : what is a ? answer :')
if __name__=='__main__':unittest.main()
