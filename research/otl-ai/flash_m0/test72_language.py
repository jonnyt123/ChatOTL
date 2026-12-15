import unittest
import torch
from torch.nn import functional as F
import language72 as l

class EvidenceMargin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows=[dict(source=s,split='train',label=y,a='a driver thanked a nurse',b=b)
                  for s in ('snli','mnli') for y,b in enumerate(('a driver thanked a nurse','a driver thanked a doctor','a nurse thanked a driver'))]
        cls.binding=l.prior.comparison(dict(source='snli',split='train',a='a driver thanked a nurse',
                                            b='a driver thanked a nurse',foil='a nurse thanked a driver'),0,'train')
    def test_margin_prefers_correct_gold(self):
        good=F.log_softmax(3*torch.eye(3).repeat(2,1),1)
        wrong=F.log_softmax(torch.tensor([[3.,0.,0.]]*6),1)
        self.assertLess(l.evidence_margin(good,self.rows),l.evidence_margin(wrong,self.rows))
    def test_negative_mass_is_not_gold(self):
        logits=torch.tensor([[3.,0.,0.],[1.,.9,0.],[1.,0.,.9]]*2)
        better=logits.clone()
        better[1::3,1]+=1
        better[2::3,2]+=1
        self.assertLess(l.evidence_margin(F.log_softmax(better,1),self.rows),
                        l.evidence_margin(F.log_softmax(logits,1),self.rows))
    def test_no_heldout_or_foil_labels(self):
        for source,split in [('hans','test'),('binding','train'),('snli','validation')]:
            rows=[dict(z) for z in self.rows]
            rows[0].update(source=source,split=split)
            with self.assertRaises(ValueError):
                l.evidence_margin(F.log_softmax(torch.zeros(6,3),1),rows)
    def test_controls_match_prior_objective(self):
        m,_=l.init('context_control')
        rows=self.rows+self.binding
        x,t=l.batch(rows,True,True)
        m.eval()
        self.assertTrue(torch.equal(l.objective(m,rows,x,t,'context_control'),l.prior.objective(m,rows,x,t)))
    def test_matched_initialization_and_gradients(self):
        base,_=l.init(l.ARMS[0])
        rows=self.rows+self.binding
        for arm in l.ARMS:
            m,_=l.init(arm)
            self.assertTrue(l.equal(base.state_dict(),m.state_dict()))
            loss=l.objective(m,rows,*l.batch(rows,arm.startswith('context'),True),arm)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters()))
    def test_budget_and_ledger(self):
        self.assertEqual(l.budget()['positions'],49152000)
        self.assertEqual(l.budget()['primary'],23920)
        self.assertEqual(l.budget()['replay'],80)
        db=l.old.prev.old.l.ledger_open(':memory:')
        l.reserve(db,l.ARMS[0])
        with self.assertRaises(ValueError):
            l.reserve(db,l.ARMS[0])
        db.close()
