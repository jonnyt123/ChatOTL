import unittest,random,torch
import router63 as r
import router62 as old
import primitive61 as prior
class Foundation63(unittest.TestCase):
    def test_unique(self):
        a=r.fixtures();self.assertEqual(len(a),len({x['text'].casefold() for x in a}))
    def test_archive(self):
        a=r.fixtures()
        held={x['text'].casefold() for x in prior.router_rows() if x['split']!='train'}
        self.assertEqual(held,{x['text'].casefold() for x in a if x['split']=='archive61'})
        self.assertFalse(held&{x['text'].casefold() for x in r.data()})
        for s in ('validation','test','template'):
            self.assertEqual({x['text'] for x in old.fixtures() if x['split']==s},{x['text'] for x in a if x['split']=='archive62-'+s})
    def test_lexical_families(self):
        a=[{w for group in r.LEX[s] for w in group}|set(r.BAD[s]) for s in ('train','validation','test')]
        self.assertFalse(a[0]&a[1] or a[0]&a[2] or a[1]&a[2])
    def test_template_families(self):
        a=[set(r.T[s]) for s in ('train','validation','test')]
        self.assertFalse(a[0]&a[1] or a[0]&a[2] or a[1]&a[2])
    def test_pairs(self):
        a=r.data()
        for row in a:
            if row['label']<4:self.assertTrue(any(x['pair']==row['pair'] and x['label']==4 for x in a))
    def test_balance(self):
        p=r.pools()
        for arm in r.ARMS:
            rng=random.Random(63)
            for _ in range(32):
                a=r.sampler(rng,arm,p)
                self.assertEqual(sorted(x['label'] for x in a),[0,1,2,3,4,4,4,4])
    def test_gate(self):
        z=dict(valid=100,invalid=100,false_reject=30,false_accept=5,wrong_accepted=3)
        self.assertTrue(r.gate(z))
        for patch in (dict(false_reject=31),dict(false_accept=6),dict(wrong_accepted=4),dict(false_reject=100)):
            self.assertFalse(r.gate(dict(z,**patch)))
    def test_shapes(self):
        torch.set_num_threads(1)
        x,_=old.batch(r.data()[:8])
        for arm in r.ARMS:
            m,_,_=r.init(arm,prior.Router())
            self.assertEqual(tuple(m(x).shape),(8,5))
    def test_inheritance(self):
        frozen=prior.Router()
        m,_,_=r.init('continue',frozen)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(m.parameters(),frozen.parameters())))
    def test_bounds(self):
        self.assertLessEqual(len(r.ARMS)+1,4)
        self.assertLessEqual(r.STEPS,6000)
        self.assertLessEqual(len(r.ARMS)*(r.STEPS+r.REPLAY)*8*r.WIDTH,49152000)
if __name__=='__main__':unittest.main()
