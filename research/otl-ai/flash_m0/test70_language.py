import unittest
from unittest.mock import patch

import torch
import language70 as l


class RoleTests(unittest.TestCase):
    a=dict(a='A driver thanked the painter.',b='A painter thanked the driver.')
    b=dict(a='A driver thanked the painter.',b='A driver thanked the painter.')

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_inputs_no_tag_leakage(self):
        z=dict(self.a,roles=[[0,1,3,0,2],[0,1,3,0,2]])
        for context in (False,True):
            x,t=l.batch([z],context,True)
            x2,t2=l.batch([self.a],context)
            self.assertTrue(l.equal(x,x2))
            self.assertTrue(t2.eq(-100).all())
            self.assertTrue(t.ne(-100).all())

    def test_order_sensitivity(self):
        for arm in l.d.ARMS:
            m,_=l.init(arm)
            m.eval()
            x,_=l.batch([self.a,self.b],arm.startswith('context'))
            n,s,_=m(*x)
            self.assertEqual(torch.equal(n[0],n[1]),arm.startswith('lexical'))
            if arm.endswith('split'):
                self.assertTrue(torch.allclose(n.exp().sum(1),torch.ones(2)))

    def test_matched_initialization(self):
        a,_=l.init('lexical_ce')
        for arm in l.d.ARMS:
            b,_=l.init(arm)
            self.assertTrue(l.equal(a.state_dict(),b.state_dict()))
            self.assertFalse(hasattr(b,'route'))

    def test_batch_padding(self):
        m,_=l.init('context_split')
        m.eval()
        z=dict(a='A baker',b='This is a short sentence about a baker and a chef.')
        x=m(*l.batch([self.a,z],True)[0])[0][0]
        y=m(*l.batch([self.a],True)[0])[0][0]
        self.assertLessEqual((x-y).abs().max().item(),2e-5)

    def test_gradients(self):
        g=[dict(self.a,roles=[[0,1,3,0,2],[0,1,3,0,2]],label=i) for i in [0,1,2,0,1,2,0,1]]
        m,_=l.init('context_split')
        l.objective(m,g,*l.batch(g,True,True)).backward()
        for w in m.parameters():
            self.assertTrue(torch.isfinite(w.grad).all())
        self.assertGreater(m.tag.weight.grad.abs().sum().item(),0)

    def test_caps(self):
        for field,value in [('REPLAY',21),('STEPS',5981),('POSITIONS',2049)]:
            with patch.object(l.d,field,value):
                self.assertRaises(ValueError,l.d.budget)

    def test_locked(self):
        db=l.prev.old.l.ledger_open(':memory:')
        l.reserve(db,l.d.ARMS[0])
        for arm in l.d.ARMS:
            self.assertRaises(ValueError,l.reserve,db,arm)
        db.close()

    def test_max_width(self):
        row=dict(a='x '*64,b='y '*64)
        self.assertEqual(2*l.batch([row]*8,True)[0][0].numel(),2048)
        self.assertRaises(ValueError,l.batch,[dict(row,a='x '*65)],True)

    def test_checkpoint_smoke(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            path=folder+'/initial.pt'
            m,o=l.init('lexical_ce')
            l.prev.save(path,m,o,'lexical_ce',0,'test')
            r,_=l.restore(path,'lexical_ce',0,'test')
            self.assertTrue(l.equal(m.state_dict(),r.state_dict()))
            self.assertRaises(ValueError,l.restore,path,'lexical_split',0,'test')
