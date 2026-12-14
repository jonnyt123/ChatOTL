import unittest,random,torch,tempfile,pathlib
import continue64 as c
class Continuation64(unittest.TestCase):
    def test_families(self):
        for groups in ([{w for g in c.PAIRS[s] for w in g}|set(c.BAD[s]) for s in ('train','validation','test')],[set(c.T[s]) for s in ('train','validation','test')]):
            self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    def test_history(self):
        a=c.fixtures();self.assertEqual(len(a),len({x['text'].casefold() for x in a}))
        held={x['text'].casefold() for x in c.r.fixtures() if x['split']!='train'}
        self.assertTrue(held.issubset({x['text'].casefold() for x in a if x['split'].startswith('archive')}))
        train,legacy=c.training();self.assertFalse(held&{x['text'].casefold() for x in train+legacy})
    def test_panels(self):
        for s in ('validation','lexical','template','combined'):
            self.assertEqual(set(x['label'] for x in c.fixtures() if x['split']==s),set(range(5)))
    def test_groups(self):
        p=c.pools()
        self.assertGreater(len(p['groups']),20)
        for g in p['groups']:
            self.assertEqual([x['label'] for x in g],[0,1,2,3])
            self.assertEqual(len({x['group'] for x in g}),1)
    def test_sampling(self):
        p=c.pools();rng=random.Random(64)
        for _ in range(30):
            rows=c.sample(rng,p);self.assertEqual(sorted(x['label'] for x in rows),[0,0,1,1,2,2,3,3]+[4]*8)
            self.assertEqual(len({x['group'] for x in rows[:4]}),1)
    def test_margin(self):
        target=torch.tensor([0,1])
        good=torch.tensor([[3.,0.,0.,0.],[0.,3.,0.,0.]])
        bad=torch.zeros(2,4,requires_grad=True)
        self.assertEqual(float(c.margin(good,target)),0.)
        loss=c.margin(bad,target);loss.backward();self.assertGreater(float(bad.grad.abs().sum()),0)
    def test_pin(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'audit';p.write_text('{}')
            with self.assertRaises(ValueError):c.authenticate(p,d)
    def test_budget(self):
        self.assertEqual(c.r.STEPS+c.MORE,6000)
        self.assertLessEqual(len(c.r.ARMS)*(c.r.STEPS+c.MORE),24000)
        self.assertLessEqual(len(c.r.ARMS)*(c.r.STEPS+c.r.REPLAY+c.MORE+c.REPLAY)*c.r.BATCH*c.r.WIDTH,49152000)
if __name__=='__main__':unittest.main()
