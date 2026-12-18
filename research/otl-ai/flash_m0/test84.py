import unittest
import torch
import neural84 as n
import train84 as t


class Transfer(unittest.TestCase):
    def test_matched_schedule(self):
        a,b = [t.schedule('a',mode,17484,5120) for mode in t.MODES]
        self.assertEqual(len(a),1200)
        for x,y in zip(a,b,strict=True):
            self.assertEqual(x[:8],y[:8])
            self.assertTrue(all(k<17484 for k in x))
            self.assertTrue(all(17484<=k<22604 for k in y[8:]))
            self.assertEqual(len(set(y)),16)

    def test_cap(self):
        self.assertEqual((t.STEPS+t.REPLAY)*4*4096,19791872)

    def test_affinity(self):
        f = n.affinity('chase',['chair','chase'])
        self.assertEqual(f[0],1.)
        self.assertGreater(f[2],0.)

    def test_seed_and_gradient_coverage(self):
        head,opt = t.init('a')
        model = n.net.BindingNet().requires_grad_(False).eval()
        rows = [dict(a='The pilot is helping the driver.',b='The driver is helping the pilot.')]
        features = n.encode(model,rows)
        self.assertTrue(torch.allclose(head(*features),features[0],atol=1e-6))
        head(*features).sum().backward()
        self.assertEqual(len(list(head.parameters())),13)
        self.assertTrue(all(w.grad is not None for w in head.parameters()))
        self.assertTrue(all(w.grad is None for w in model.parameters()))
        self.assertFalse(opt.state)

    def test_padding(self):
        head,_ = t.init('b')
        torch.nn.init.normal_(head.output.weight,std=.1)
        model = n.net.BindingNet().requires_grad_(False).eval()
        row = dict(a='People sit.',b='People stand.')
        other = dict(a='A large group of people is running.',b='A group is here.')
        a = head(*n.encode(model,[row]))
        b = head(*n.encode(model,[row,other]))[:1]
        self.assertLess(float((a-b).abs().max().detach()),2e-5)
