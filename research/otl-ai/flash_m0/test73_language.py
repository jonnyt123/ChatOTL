import unittest
import torch
from torch.nn import functional as F
import language73 as l

class MatchedContrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows=[dict(source=s,split='train',label=y,a='a driver thanked a nurse',b=b)
                  for s in ('snli','mnli') for y,b in enumerate(('a driver thanked a nurse','a driver thanked a doctor','a nurse thanked a driver'))]
        cls.binding=l.prior.comparison(dict(source='snli',split='train',a='a driver thanked a nurse',
                                            b='a driver thanked a nurse',foil='a nurse thanked a driver'),0,'train')
    def test_diagonal_ranking(self):
        good=F.log_softmax(3*torch.eye(3).repeat(2,1),1)
        bad=F.log_softmax(3*torch.eye(3).roll(1,1).repeat(2,1),1)
        self.assertLess(l.matched_contrast(good,self.rows),l.matched_contrast(bad,self.rows))
    def test_no_cross_premise_ranking(self):
        rows=[dict(z,a=str(i)) for i,z in enumerate(self.rows)]
        n=torch.zeros(6,3,requires_grad=True)
        loss=l.matched_contrast(n,rows)
        loss.backward()
        self.assertEqual(loss.item(),0.)
        self.assertEqual(n.grad.abs().sum().item(),0.)
    def test_gold_train_only(self):
        for change in (dict(source='hans'),dict(source='binding'),dict(split='validation'),dict(label=1)):
            rows=[dict(z) for z in self.rows]
            rows[0].update(change)
            with self.assertRaises(ValueError): l.matched_contrast(torch.zeros(6,3),rows)
    def test_seed_pairs(self):
        models=[l.init(a)[0] for a in l.ARMS]
        self.assertTrue(l.equal(models[0].state_dict(),models[1].state_dict()))
        self.assertTrue(l.equal(models[2].state_dict(),models[3].state_dict()))
        self.assertFalse(l.equal(models[0].state_dict(),models[2].state_dict()))
        self.assertEqual(l.budget()['positions'],49152000)
    def test_gradient_and_control(self):
        rows=self.rows+self.binding
        for arm in l.ARMS:
            m,_=l.init(arm)
            x,t=l.batch(rows,True,True)
            m.eval()
            loss=l.objective(m,rows,x,t,arm)
            if '_control_' in arm:
                self.assertTrue(torch.equal(loss,l.prior.objective(m,rows,x,t)))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters()))
    def test_fresh_quarantine(self):
        rows=[dict(z,source='snli',split='validation',group='image1',index=i,id=str(i)) for i,z in enumerate(self.rows[:3])]
        block=l.c70.Block()
        self.assertEqual([z['label'] for z in l.fresh_panel(rows,block)],[0,1,2])
        self.assertEqual(l.fresh_panel(rows,block),[])
        block=l.c70.Block()
        block.add_text(rows[1]['b'])
        self.assertEqual(l.fresh_panel(rows,block),[])
    def test_fresh_train_rejected(self):
        with self.assertRaises(ValueError): l.fresh_panel(self.rows,l.c70.Block())
