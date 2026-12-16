import unittest
import panel81 as p


class Panels(unittest.TestCase):
    def test_scope(self):
        p.verify(p.fit(),p.fresh(),p.panel80.build())

    def test_overlap(self):
        x = p.fresh()
        x[0]['b'] = p.fit()[0]['b']
        with self.assertRaises(ValueError):
            p.verify(p.fit(),x,p.panel80.build())

    def test_labels(self):
        rows = p.fresh()
        self.assertEqual(p.metrics(rows,[x['label'] for x in rows])['balanced'],1)
        self.assertEqual(p.metrics(rows,[1]*len(rows))['balanced'],1/3)

    def test_abstention(self):
        with self.assertRaises(ValueError):
            p.metrics(p.fresh(),[None]*4608)


class Solver(unittest.TestCase):
    def test_permutation(self):
        import learn81 as l
        x = l.torch.tensor([[[1.,3.,2.],[4.,1.,0.]],[[0.,2.,1.],[1.,2.,0.]]])
        self.assertEqual(l.aggregate(x),[0,1])
        self.assertEqual(l.aggregate(x.flip(1)),[0,1])

    def test_fit(self):
        import learn81 as l
        x = l.torch.eye(3,dtype=l.torch.double)
        y = l.torch.arange(3)
        scores,state = l.classify(x,x,y)
        from safetensors.torch import save,load
        restored = load(save(state))
        self.assertTrue(l.torch.equal(restored['alpha'],state['alpha']))
        self.assertEqual(scores.argmax(1).tolist(),y.tolist())
        with self.assertRaises(ValueError):
            l.classify(x*0,x,y)

    def test_unseen_names(self):
        import learn81 as l
        x = l.align([('a b','b a'),('c d','d c'),('c d','c d')],[])
        self.assertTrue(l.torch.equal(x[0],x[1]))
        self.assertFalse(l.torch.equal(x[1],x[2]))


class Stress(unittest.TestCase):
    def test_semantics(self):
        import stress81
        import audit81
        rows = stress81.build()
        audit81.validate(rows)
        self.assertEqual(len(rows),3072)
        self.assertEqual(len({(r['a'],r['b']) for r in rows}),3072)
        self.assertFalse({r['a'] for r in rows} & {r['a'] for r in p.fresh()+p.fit()})

    def test_false_neutral(self):
        import stress81
        import audit81
        row = stress81.build()[0]
        with self.assertRaises(ValueError):
            audit81.validate([dict(row,label=1)])
