import unittest
import holdout82 as h


class Symmetry(unittest.TestCase):
    def test_holdout(self):
        rows=h.build()
        self.assertEqual(len(rows),4608)
        self.assertEqual(len({(r['a'],r['b']) for r in rows}),4608)
        self.assertLessEqual(max(len(r['a']) for r in rows),128)
        self.assertFalse(set(' '.join(h.PEOPLE+h.VERBS).split()) &
                         set(' '.join(h.p.TRAIN+h.p.ACTIONS+h.p.TEST+h.p.NEW).split()))

    def test_idempotent(self):
        import symmetry82 as s
        x = s.torch.tensor([[0,1,0],[1,0,0],[1,1,1],[0,0,1]])
        y = s.symmetric(x)
        self.assertTrue(s.torch.equal(y,s.symmetric(y)))
        self.assertTrue(s.torch.equal(y[0],y[1]))
        self.assertTrue(s.torch.equal(x[1:],y[1:]))
