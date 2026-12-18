import unittest
from diagnose84 import errors,groups


class Diagnostics(unittest.TestCase):
    def test_swapped_predictions(self):
        v=errors('0012','0112','1012','1111')
        self.assertEqual(v['classes']['entailment']['fixed'],1)
        self.assertEqual(v['classes']['entailment']['lost'],1)
        self.assertEqual(v['balanced_before'],v['balanced_after'])

    def test_imbalance(self):
        v=errors('000012','000000','000012','111111')
        self.assertAlmostEqual(v['balanced_before'],1/3)
        self.assertEqual(v['balanced_after'],1.)

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            errors('012','012','012','110')

    def test_full_premise(self):
        rows=[dict(a='p',label=0)]*12
        report=groups(rows,'0'*11+'1','0'*12)
        self.assertEqual((report['complete_whole'],report['complete_clauses']),(0,1))
        with self.assertRaises(ValueError):
            groups(rows[:10],'0'*10,'0'*10)
