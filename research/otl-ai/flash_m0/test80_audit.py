import unittest
from close80 import compare
from audit80 import truth
from panel80 import build


class Audit(unittest.TestCase):
    def test_semantics(self):
        for row in build():
            self.assertEqual(row['label'],truth(row))

    def test_abstention_is_unscored(self):
        rows = build()[:4]
        labels = [r['label'] for r in rows]
        base = dict(whole=labels,strongest_clause=labels)
        result = compare(rows,labels[:2]+[None,None],base)
        self.assertEqual(result['all_answered']['correct'],2)
        self.assertEqual(result['abstained'],2)
        with self.assertRaises(ValueError):
            compare(rows,labels,base)

    def test_invalid_output(self):
        with self.assertRaises(ValueError):
            compare(build()[:1],[True],{})
