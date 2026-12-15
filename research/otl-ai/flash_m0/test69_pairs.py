import unittest
import pairs69 as p


class Pairs(unittest.TestCase):
    row = dict(a='The painter thanked the editor.',b='The editor thanked the painter.')

    def test_order_invariance(self):
        x,y = p.encode(self.row,False)
        self.assertEqual(x,y)

    def test_argument_crossing(self):
        x,y = p.encode(self.row,True)
        self.assertNotEqual(x,y)
        self.assertTrue(x[1][1][9])
        self.assertFalse(p.encode(dict(a=self.row['a'],b=self.row['a']),True)[0][1][1][9])

    def test_negation(self):
        x,_ = p.encode(dict(a='They did not arrive', b='They arrived'),True)
        self.assertTrue(x[1][-1][7])
        self.assertFalse(x[1][0][7])

    def test_no_truncation(self):
        self.assertRaises(ValueError,p.words,'é'*65)

    def test_bounds(self):
        self.assertEqual(p.budget()['positions'],49152000)
        self.assertEqual(p.budget()['primary'],11920)

    def test_quarantine(self):
        for split in ('test','validation'):
            self.assertRaises(ValueError,p.plan,{'snli/train':[dict(source='snli',split=split)]})

    def test_schedule(self):
        rows = {s+'/train':[dict(self.row,source=s,genre='travel',split='train',index=i,label=i%n)
                            for i in range(n*(1800 if s=='mnli' else 3000))] for s,n in p.SOURCES.items()}
        rows['hans/test']=[None]
        plan=p.plan(rows)
        self.assertEqual(len(plan),2980)
        self.assertEqual(len({z[4]['index'] for z in plan}),1800)
        self.assertEqual(p.trace(plan[0]),p.trace(p.plan(rows)[0]))
        rows['mnli/train'][0]['genre']='telephone'
        self.assertRaises(ValueError,p.plan,rows)
