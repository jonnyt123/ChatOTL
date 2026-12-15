import unittest
import sqlite3
import torch
import language69 as l


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matched(self):
        m,_=l.init(l.p.ARMS[0])
        for arm in l.p.ARMS[1:]:
            self.assertTrue(l.equal(l.init(arm)[0].state_dict(),m.state_dict()))
        self.assertFalse(hasattr(m,'route'))

    def test_permutations(self):
        a=dict(a='A courier follows the cyclist', b='A cyclist follows the courier')
        b=dict(a=a['a'],b=a['a'])
        m,_=l.init(l.p.ARMS[0])
        m.eval()
        for context in (False,True):
            n,_=m(*l.batch([a,b],context))
            self.assertEqual(torch.equal(n[0],n[1]),not context)

    def test_negative_margin(self):
        n=torch.zeros(8,3,requires_grad=True)
        s=torch.zeros(8,2,requires_grad=True)
        loss=l.objective(n,s,torch.tensor([0,1,2,0,1,2,0,1]),True,torch.ones(8))
        loss.backward()
        self.assertLess(n.grad[2,2],n.grad[1,1])
        self.assertLess(s.grad[6,0],0)

    def test_locked(self):
        db=l.old.l.ledger_open(':memory:')
        l.reserve(db,l.p.ARMS[0])
        for arm in l.p.ARMS:
            self.assertRaises(ValueError,l.reserve,db,arm)
        db.close()

    def test_over_budget(self):
        from unittest.mock import patch
        with patch.object(l.p,'STEPS',2981):
            self.assertRaises(ValueError,l.p.budget)
