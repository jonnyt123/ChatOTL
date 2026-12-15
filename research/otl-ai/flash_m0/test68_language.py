import unittest,random,torch
from model import equal
import language68 as l
class Language68(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.p65,_,_=l.l.r65.init('byte');cls.p64,_,_=l.l.r64.init('attention')
        cls.p67,_,_=l.l.init(cls.p65)
        with torch.no_grad():cls.p67.shared.emb.weight[1].add_(.25)
        cls.p65.eval();cls.p64.eval();cls.p67.eval()
        cls.rows={}
        for source,n in [('snli',3),('mnli',3),('paws',2)]:
            cls.rows[source+'/train']=[dict(source=source,split='train',index=i,id=str(i),label=i%n,a=f'The {source} person reads book {i}.',b=f'The {source} person walks {i}.') for i in range(n*4)]
        cls.p=l.pools(cls.rows)
    def test_matched(self):
        a,_=l.init(self.p67,'inherited_self');b,_=l.init(self.p67,'inherited_cross');c,_=l.init(self.p67,'random_cross')
        self.assertTrue(equal(a.state_dict(),b.state_dict()))
        self.assertEqual(sum(t.numel() for t in a.parameters()),sum(t.numel() for t in c.parameters()))
        self.assertFalse(equal(a.shared.state_dict(),c.shared.state_dict()))
        for k in self.p67.state_dict():self.assertTrue(torch.equal(a.state_dict()[k],self.p67.state_dict()[k]),k)
    def test_attention(self):
        a,_=l.init(self.p67,'inherited_self');b,_=l.init(self.p67,'inherited_cross');a.eval();b.eval()
        x=torch.tensor([l.l.encode('A dog is running.'),l.l.encode('A cat is asleep.')])
        with torch.no_grad():
            p,_=a.pairs(x,'snli');q,_=b.pairs(x,'snli')
            self.assertFalse(torch.equal(p,q))
            s,_=b.pairs(x,'paws');t,_=b.pairs(x.flip(0),'paws')
        self.assertTrue(torch.allclose(s,t,atol=2e-5,rtol=0))
    def test_schedule(self):
        batches=[l.sample(self.p,i) for i in range(4)]
        self.assertEqual(batches[0],l.sample(self.p,0))
        self.assertEqual([z['label'] for z in batches[0][0]],[0,1,2,0,1,2])
        self.assertEqual([z['label'] for z in batches[0][1]],[0,1])
        self.assertEqual(len(batches[0][3]),16)
        for i in range(6):self.assertEqual(len({b[0][i]['index'] for b in batches}),4)
        for i in range(2):self.assertEqual(len({b[1][i]['index'] for b in batches}),4)
        self.assertEqual(batches[0][0],l.sample(self.p,4)[0])
    def test_gradients(self):
        batch=l.sample(self.p,0)
        for arm in l.ARMS:
            m,_=l.init(self.p67,arm);loss=l.loss_for(m,(self.p65,self.p64),batch);loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters()))
            self.assertGreater(float(m.q.weight.grad.abs().sum()),0)
            self.assertGreater(float(m.k.weight.grad.abs().sum()),0)
    def test_recovery(self):
        import tempfile,pathlib
        m,o=l.init(self.p67,'inherited_cross')
        teachers=(self.p65,self.p64)
        l.advance(m,o,teachers,self.p,0,1)
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'checkpoint.pt';l.save(p,m,o,'inherited_cross',1,'test')
            a=l.advance(m,o,teachers,self.p,1,2)
            z,zo=l.restore(p,self.p67,'inherited_cross',1,'test')
            b=l.advance(z,zo,teachers,self.p,1,2)
            self.assertEqual(a,b);self.assertTrue(equal(m.state_dict(),z.state_dict()));self.assertTrue(equal(o.state_dict(),zo.state_dict()))
    def test_budget(self):
        self.assertEqual(l.POSITIONS,7680)
        self.assertEqual(3*(l.STEPS+l.REPLAY)*l.POSITIONS,46540800)
        self.assertLessEqual(3*(l.STEPS+l.REPLAY)*l.POSITIONS,l.CAP)
        self.assertLessEqual(l.STEPS,6000)
    def test_overlap(self):
        self.assertEqual(l.overlap(dict(a='a dog chased a cat',b='a cat chased a dog')),'high')
        self.assertEqual(l.overlap(dict(a='the dog walks',b='a person is reading')),'low')
if __name__=='__main__':unittest.main()
