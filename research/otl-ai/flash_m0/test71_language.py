import unittest
from unittest.mock import patch
import torch
import language71 as l


class Binding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        z=dict(l.d.clause('A driver thanked a nurse',[0,1,3,0,2]),source='snli',split='train')
        cls.examples=l.comparison(z,0,'train')

    def test_matched(self):
        base,_=l.init(l.d.ARMS[0])
        for arm in l.d.ARMS:
            m,_=l.init(arm)
            self.assertTrue(l.equal(base.state_dict(),m.state_dict()))
            self.assertFalse(hasattr(m,'route'))

    def test_lexical_invariant(self):
        for arm in l.d.ARMS:
            m,_=l.init(arm)
            a,b=l.structural(m,arm,self.examples)
            self.assertEqual(abs(a-b)<1e-6,arm.startswith('lexical'))

    def test_role_exchange(self):
        prob=torch.eye(4)[torch.tensor([[1,3,2],[1,3,2]])]
        x=l.relations(prob,torch.tensor([[2,1,0],[2,1,0]]))
        self.assertEqual(x[0,0,6].item(),1)
        self.assertEqual(x[0,0,18].item(),1)
        self.assertEqual(l.relations(prob,torch.full((2,3),-1)).abs().sum(),0)

    def test_isolation(self):
        for split in ('validation','test'):
            self.assertRaises(ValueError,l.comparison,dict(source='snli',split=split),1,'train')

    def test_binding_identity(self):
        seen,groups=l.d.c.quarantine(self.examples)
        self.assertFalse(groups)
        self.assertEqual(seen,{l.d.c.sentkey('A driver thanked a nurse'),
                               l.d.c.sentkey('A nurse thanked a driver')})
        self.assertEqual(l.d.c.sentkey(self.examples[0]['a']),l.d.c.sentkey(self.examples[0]['b']))

    def test_gradient(self):
        m,_=l.init('context_bind')
        g=[dict(self.examples[0],source='mnli',label=i) for i in (0,1,2,0,1,2)]+self.examples
        loss=l.objective(m,g,*l.batch(g,True,True))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(m.tag.weight.grad.abs().sum(),0)
        self.assertGreater(m.nli.weight.grad.abs().sum(),0)
        self.assertGreater(m.paraphrase.weight.grad.abs().sum(),0)
        self.assertTrue(all(w.grad is not None for w in m.parameters()))

    def test_cap(self):
        with patch.object(l.d,'STEPS',5981):
            self.assertRaises(ValueError,l.d.budget)

    def test_ledger(self):
        db=l.old.prev.old.l.ledger_open(':memory:')
        l.reserve(db,l.d.ARMS[0])
        for arm in l.d.ARMS:
            self.assertRaises(ValueError,l.reserve,db,arm)
        db.close()

    def test_no_clipping(self):
        self.assertRaises(ValueError,l.batch,[dict(a='x '*65,b='a cat')],True)
