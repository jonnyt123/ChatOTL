import unittest,random,torch
from model import equal
import language67 as l
class Language67(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.parent,_,_=l.r65.init('byte');cls.teacher,_,_=l.r64.init('attention')
        cls.parent.eval();cls.teacher.eval()
        train=[{'a':f'A person reads a book {k}.','b':f'A person is standing {k}.','label':k} for k in range(3)]
        paraphrase=[{'a':f'The child sees a dog {k}.','b':f'The dog sees a child {k}.','label':k} for k in range(2)]
        cls.p=l.pools({'snli/train':train,'paws/train':paraphrase})
    def test_mask(self):
        x,y=l.mask_words('This sentence has words.',random.Random(1))
        self.assertEqual(len(x),128);self.assertEqual(len(y),128)
        self.assertEqual(sum(v==l.MASK for v in x),sum(v!=-100 for v in y))
        self.assertGreater(sum(v!=-100 for v in y),0)
        self.assertTrue(all(t==-100 for t in y[24:]))
    def test_internal_copy(self):
        m,_,_=l.init(self.parent);m.eval()
        original=self.parent.state_dict();copy=m.shared.state_dict()
        for k,v in original.items():
            x=copy[k][:257] if k=='emb.weight' else copy[k][:,:64] if k=='pos' else copy[k]
            self.assertTrue(torch.equal(x,v),k)
        rows=l.sample(random.Random(1),self.p)[2];x,_=l.r65.old.batch(rows)
        with torch.no_grad():self.assertTrue(torch.allclose(m(x),self.parent(x),atol=2e-5,rtol=0))
    def test_determinism(self):
        a,_,_=l.init(self.parent);b,_,_=l.init(self.parent)
        self.assertTrue(equal(a.state_dict(),b.state_dict()))
        self.assertEqual(l.sample(random.Random(5),self.p),l.sample(random.Random(5),self.p))
    def test_balanced(self):
        n,s,r,m=l.sample(random.Random(1),self.p)
        self.assertEqual([z['label'] for z in n],[0,1,2])
        self.assertEqual([z['label'] for z in s],[0,1])
        self.assertEqual([z['label'] for z in r],[0,1,2,3,4,4,4,4])
        self.assertEqual(len(m),10)
    def test_gradients(self):
        batch=l.sample(random.Random(1),self.p)
        for arm in l.ARMS:
            m,_,_=l.init(self.parent);loss=l.loss_for(m,(self.parent,self.teacher),batch,arm);loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters()))
            self.assertGreater(float(m.nli[0].weight.grad.abs().sum()),0)
            self.assertGreater(float(m.paraphrase[0].weight.grad.abs().sum()),0)
            self.assertGreater(float(m.mask_bias.grad.abs().sum()),0)
    def test_symmetric_paraphrase(self):
        m,_,_=l.init(self.parent);m.eval();x=torch.tensor([l.encode('A cat walks.'),l.encode('A dog walks.')])
        with torch.no_grad():
            a,_=m.pairs(x,'paws');b,_=m.pairs(x.flip(0),'paws')
        self.assertTrue(torch.equal(a,b))
    def test_budget(self):
        self.assertEqual(l.POSITIONS,4096);self.assertEqual(3*(l.STEPS+l.REPLAY)*l.POSITIONS,46940160)
        self.assertLessEqual(3*(l.STEPS+l.REPLAY)*l.POSITIONS,l.CAP)
        self.assertLessEqual(l.STEPS,6000)
if __name__=='__main__':unittest.main()
