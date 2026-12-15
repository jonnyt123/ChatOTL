import unittest
import torch
import language78 as l
from model import equal
class BlendTests(unittest.TestCase):
    def test_unmatched_excludes_padding_and_anchors(self):
        v=torch.tensor([[[8.],[3.],[99.]]])
        mask=torch.tensor([[[True],[True],[False]]])
        valid=torch.tensor([[[True],[False],[False]]])
        self.assertEqual(l.evidence_max(v,mask,valid).item(),3.)
    def test_fully_matched_fallback(self):
        v=torch.tensor([[[8.],[3.],[99.]]])
        mask=torch.tensor([[[True],[True],[False]]])
        self.assertEqual(l.evidence_max(v,mask,mask).item(),8.)
    def test_initial_capacity_and_rng(self):
        for suffix in ('a','b'):
            a,_=l.init('context_control_'+suffix)
            rng=torch.get_rng_state().clone()
            b,_=l.init('context_blend_'+suffix)
            self.assertTrue(equal(a.state_dict(),b.state_dict()))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
    def test_gradients(self):
        m,_=l.init('context_blend_a')
        x,_=l.l.batch([dict(a='a dog runs',b='a dog walks'),dict(a='a nurse smiles',b='a nurse smiles')],True)
        n,s,t=m(*x)
        (n.square().mean()+s.square().mean()+t.square().mean()).backward()
        self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters()))

    def test_blend_preserves_global_signal(self):
        v=torch.tensor([[[8.],[3.],[99.]]])
        mask=torch.tensor([[[True],[True],[False]]])
        valid=torch.tensor([[[True],[False],[False]]])
        self.assertEqual(l.blend_max(v,mask,valid).item(),5.5)
    def test_blend_fully_matched(self):
        v=torch.tensor([[[8.],[3.],[99.]]])
        mask=torch.tensor([[[True],[True],[False]]])
        self.assertEqual(l.blend_max(v,mask,mask).item(),8.)
    def test_blend_both_paths_receive_gradients(self):
        v=torch.tensor([[[8.],[3.],[99.]]],requires_grad=True)
        mask=torch.tensor([[[True],[True],[False]]])
        valid=torch.tensor([[[True],[False],[False]]])
        l.blend_max(v,mask,valid).sum().backward()
        self.assertTrue(torch.equal(v.grad,torch.tensor([[[.5],[.5],[0.]]])))
