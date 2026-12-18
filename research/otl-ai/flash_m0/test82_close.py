import unittest
from unittest.mock import patch

import close82 as audit


class ClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = audit.holdout()
        cls.labels = [r['label'] for r in cls.rows]

    def test_perfect(self):
        report = audit.compare(self.rows,self.labels,self.labels)
        self.assertEqual((report['correct'],report['fixed'],report['regressed']),(4608,0,0))

    def test_balanced_changes_do_not_hide_regressions(self):
        def wrong_at(index):
            query = self.rows[index]
            signature = (set(query['a'][:-1].split('. ')),query['b'])
            return [(y+1)%3 if (set(r['a'][:-1].split('. ')),r['b'])==signature else y
                    for r,y in zip(self.rows,self.labels,strict=True)]
        report = audit.compare(self.rows,wrong_at(0),wrong_at(1))
        self.assertEqual(report['before'],report['correct'])
        self.assertEqual((report['fixed'],report['regressed']),(2,2))

    def test_order_sensitive_error(self):
        pred = list(self.labels)
        pred[0] = (pred[0]+1)%3
        with self.assertRaisesRegex(ValueError,'order drift'):
            audit.compare(self.rows,self.labels,pred)

    def test_label_tampering(self):
        rows = list(self.rows)
        rows[0] = dict(rows[0],label=(self.labels[0]+1)%3)
        with patch.object(audit.holdout82,'build',return_value=rows):
            with self.assertRaisesRegex(ValueError,'semantics'):
                audit.holdout()

    def test_missing_predictions(self):
        with self.assertRaises(ValueError):
            audit.compare(self.rows,self.labels,self.labels[:-1])
