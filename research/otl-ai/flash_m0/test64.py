import unittest,random,torch
import router64 as r
import router62 as old
class Foundation64(unittest.TestCase):
    def test_families(self):
        for groups in ([{w for a in r.LEX[s] for w in a}|set(r.BAD[s]) for s in ('train','validation','test')],[set(r.T[s]) for s in ('train','validation','test')]):
            self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    def test_archive(self):
        rows=r.fixtures();self.assertEqual(len(rows),len({x['text'].casefold() for x in rows}))
        held={x['text'].casefold() for x in r.c.fixtures() if x['split']!='train'}
        self.assertTrue(held.issubset({x['text'].casefold() for x in rows if x['split'].startswith('archive')}))
        a,b=r.training();self.assertFalse(held&{x['text'].casefold() for x in a+b})
        self.assertGreater(len(a),500)
    def test_panels(self):
        for s in ('validation','lexical','template','combined'):
            rows=[x for x in r.fixtures() if x['split']==s]
            self.assertEqual(set(x['label'] for x in rows),set(range(5)))
    def test_pairs(self):
        a,_=r.training();neg={x['pair'] for x in a if x['label']==4}
        self.assertTrue(all(x['pair'] in neg for x in a if x['label']<4))
    def test_matched_sampling(self):
        p=r.pools();rng=random.Random(64)
        for _ in range(20):
            a=r.sample(rng,p);self.assertEqual(len(a),r.BATCH)
            self.assertEqual(sorted(x['label'] for x in a),[0,0,1,1,2,2,3,3]+[4]*8)
            self.assertTrue(all(a[i]['text']!=a[i+8]['text'] for i in range(4)))
    def test_shapes(self):
        torch.set_num_threads(1)
        x,_=old.batch(r.sample(random.Random(64),r.pools()))
        for arm in r.ARMS:
            m,_,_=r.init(arm);self.assertEqual(tuple(m(x).shape),(r.BATCH,5))
    def test_contrastive_gradient(self):
        torch.manual_seed(1);z=torch.randn(8,32,requires_grad=True)
        loss=r.contrastive(torch.nn.functional.normalize(z,dim=1),torch.tensor([0,1,2,3,0,1,2,3]))
        loss.backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertGreater(float(z.grad.abs().sum()),0)
    def test_budget(self):
        self.assertLessEqual(len(r.ARMS)+1,4);self.assertLessEqual(r.STEPS,6000)
        self.assertLessEqual(len(r.ARMS)*r.STEPS,24000)
        self.assertLessEqual(len(r.ARMS)*(r.STEPS+r.REPLAY)*r.BATCH*r.WIDTH,49152000)
if __name__=='__main__':unittest.main()
