from unittest import TestCase
import base64
import struct
import calibrate88 as c


class Calibration(TestCase):
    def test_ties_and_scope(self):
        panel = ([0,1,2],[0,1,1],{'a':{'parent':[(0.,0.,0.),(0.,0.,0.),(0.,-1.,0.)]}})
        p = dict(seeds='a',weights=[4,0,0],offset=5)
        self.assertEqual(c.predict(panel,p),[0,1,2])
        self.assertEqual(c.predict(panel,dict(p,offset=0)),[0,0,0])

    def test_constraints(self):
        base = dict(correct=100,false=10,missed=12,hard=25)
        self.assertTrue(c.feasible(base,base))
        for k,delta in [('correct',-1),('false',1),('missed',1),('hard',-1)]:
            self.assertFalse(c.feasible({**base,k:base[k]+delta},base))

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError,'length'):
            c.decode(b'',1)
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            c.decode(base64.b64encode(struct.pack('<12f',*([float('nan')]*12))),1)
        with self.assertRaisesRegex(ValueError,'validation'):
            c.fit(([0]*8641,[1]*980,{}),'a')

    def test_exact_search(self):
        y = [0,1,2]*3103
        h = [1]*1018+[0]*8291
        rows = [tuple(float(k==i) for k in range(3)) for i in y]
        weak = rows.copy()
        weak[0] = (-1.,0.,0.)
        p = (y,h,{'a':dict(parent=weak,mild=rows,guarded=weak)})
        result = c.fit(p,'a')
        self.assertEqual(result['tested'],375)
        self.assertEqual(result['validation']['missed'],0)
        self.assertEqual(result['validation']['correct'],9309)
