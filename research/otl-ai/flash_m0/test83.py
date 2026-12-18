import unittest
import action83 as a
import panel83 as p


class ActionChecks(unittest.TestCase):
    def test_scope(self):
        p.verify()

    def test_symmetric(self):
        for x in p.TRAIN:
            for y in p.TRAIN:
                self.assertEqual(a.features(x.split()[0],y.split()[1]),
                                 a.features(y.split()[1],x.split()[0]))

    def test_inflection(self):
        self.assertEqual(a.stem('packing'),a.stem('packed'))
        self.assertNotEqual(a.stem('packing'),a.stem('patting'))

    def test_no_forced_polarity(self):
        for y in range(3):
            self.assertEqual(a.apply(y,None,0),y)
            self.assertEqual(a.apply(y,1.,0),y)
            self.assertEqual(a.apply(y,-1.,0),1)

    def test_unknown_role(self):
        class Missing:
            def tag(self,text):
                return ('','','','')
        self.assertIsNone(a.predict(Missing(),{},'A.','B.'))

    def test_wrong_budget(self):
        class Empty:
            def tag(self,text):
                return ('','','','')
        with self.assertRaises(ValueError):
            a.fit([],Empty())
